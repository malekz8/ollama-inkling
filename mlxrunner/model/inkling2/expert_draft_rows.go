package inkling2

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// SSD-aware speculative verification (draft rows).
//
// A speculative verify forward runs the last accepted token (row 0) and k
// drafted tokens (rows 1..k) in one batch. With the SSD expert cache every row
// routes to its own top-k, so draft rows pull extra experts off the SSD and a
// verify step costs much more than a plain step (123 -> 204 ms for one draft
// at 1.2 GB, REPORT.md): speculation barely pays.
//
// With the draft-row policy on, row 0 keeps the threshold rule unchanged, and
// a draft row uses an expert the threshold rule would read only if it is
// resident, already read for this visit by an earlier row, or weighs at least
// DraftTau. The routing mass a draft row drops beyond what the threshold rule
// itself drops is its "extra" mass. Rows whose mean extra mass per visit
// exceeds RoughMass are rough: speculation stops accepting at the first rough
// row (mlxrunner acceptDrafts), so no rough row's output or KV cache is kept.
// What a kept draft row can differ from plain decoding is bounded by
// RoughMass per visit; inkling-kld -verify-block measures the KLD.
//
// On by default with tau 0.15 and rough mass 0.2 (2026-11-23, real weights,
// oQ4e, coding prompts: 7.6 -> 11.3 tok/s at 2250 MB with the bundled drafter,
// teacher-forced KLD 0.023 vs 0.008 for plain threshold decoding). It only
// affects speculative verify forwards, so tags without a drafter are
// unchanged. OLLAMA_INKLING_DRAFT_TAU=off restores exact verify rows.
type draftRowPolicy struct {
	On bool
	// Tau: a draft row reads an expert that no earlier row reads only if its
	// normalized weight is >= Tau (>= 1: never).
	Tau float64
	// RoughMass: the mean extra dropped mass per visit above which a draft
	// row is rough (0: any extra drop is rough).
	RoughMass float64
	// Share > 0: a draft row also drops a resident expert that no earlier
	// row of the visit uses unless its weight is >= Share. Each such expert
	// adds its whole weight read to the verify gather, so sharing experts
	// keeps a verify forward near the cost of a plain step. 0: off.
	Share float64
}

const (
	envDraftTau   = "OLLAMA_INKLING_DRAFT_TAU"
	envDraftRough = "OLLAMA_INKLING_DRAFT_ROUGH"
	envDraftShare = "OLLAMA_INKLING_DRAFT_SHARE"
	// The defaults: the fastest setting measured with no visible damage.
	defaultDraftTau   = 0.15
	defaultDraftRough = 0.2
)

var defaultDraftRowPolicy = draftRowPolicy{On: true, Tau: defaultDraftTau, RoughMass: defaultDraftRough}

func (p draftRowPolicy) String() string {
	if !p.On {
		return "off"
	}
	s := "tau:" + strconv.FormatFloat(p.Tau, 'g', -1, 64) + ":rough:" + strconv.FormatFloat(p.RoughMass, 'g', -1, 64)
	if p.Share > 0 {
		s += ":share:" + strconv.FormatFloat(p.Share, 'g', -1, 64)
	}
	return s
}

// parseDraftRowPolicy reads "off", "" (the default policy), or a tau
// number; rough may be empty (default) or a number >= 0.
func parseDraftRowPolicy(tau, rough string) (draftRowPolicy, error) {
	tau, rough = strings.TrimSpace(tau), strings.TrimSpace(rough)
	if strings.EqualFold(tau, "off") {
		return draftRowPolicy{}, nil
	}
	p := defaultDraftRowPolicy
	if tau != "" {
		v, err := strconv.ParseFloat(tau, 64)
		if err != nil || math.IsNaN(v) || v < 0 {
			return p, fmt.Errorf("%s=%q: want off or a number >= 0", envDraftTau, tau)
		}
		p.Tau = v
	}
	if rough != "" {
		r, err := strconv.ParseFloat(rough, 64)
		if err != nil || math.IsNaN(r) || r < 0 {
			return p, fmt.Errorf("%s=%q: want a number >= 0", envDraftRough, rough)
		}
		p.RoughMass = r
	}
	return p, nil
}

func draftRowPolicyFromEnv() (draftRowPolicy, error) {
	p, err := parseDraftRowPolicy(os.Getenv(envDraftTau), os.Getenv(envDraftRough))
	if err != nil || !p.On {
		return p, err
	}
	p.Share, err = parseDraftShare(os.Getenv(envDraftShare))
	return p, err
}

// parseDraftShare reads the share weight: "" or "off" is 0 (off), else a
// number in [0, 1].
func parseDraftShare(v string) (float64, error) {
	v = strings.TrimSpace(v)
	if v == "" || strings.EqualFold(v, "off") {
		return 0, nil
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(f) || f < 0 || f > 1 {
		return 0, fmt.Errorf("%s=%q: want off or a number in [0, 1]", envDraftShare, v)
	}
	return f, nil
}

// verifyState is one verify forward's per-row bookkeeping.
type verifyState struct {
	pending bool      // BeginVerify was called: the next forward is a verify forward
	on      bool      // the running forward is a verify forward with the policy on
	extra   []float64 // per row: extra dropped mass, summed over visits
	visits  int       // threshold visits of the running forward
}

// beginForward starts a forward of rows token rows of one sequence (seqs 1).
func (v *verifyState) beginForward(policy draftRowPolicy, seqs, rows int) {
	v.on = v.pending && policy.On && seqs == 1 && rows > 1
	v.pending = false
	v.visits = 0
	if v.on {
		v.extra = make([]float64, rows)
	} else {
		v.extra = nil
	}
}

// rough reports, per row, whether the row's mean extra dropped mass per visit
// exceeds the policy's limit. Row 0 is never rough. nil when the last forward
// was not a verify forward with the policy on.
func (v *verifyState) rough(policy draftRowPolicy) []bool {
	if v.extra == nil {
		return nil
	}
	out := make([]bool, len(v.extra))
	for r := 1; r < len(v.extra); r++ {
		out[r] = v.extra[r]/float64(max(v.visits, 1)) > policy.RoughMass
	}
	return out
}

// draftKeep applies the draft-row policy to one row of a visit: base holds
// what the threshold rule keeps (resident or fetched), resident which chosen
// experts are resident, loaded the experts earlier rows of this visit keep.
// It returns the row's keep flags and the extra dropped mass (norm weights).
// used holds every expert earlier rows keep (Share).
func draftKeep(p draftRowPolicy, ids []int32, norm []float64, resident, base []bool, loaded, used map[int32]bool, keep []bool) float64 {
	var extra float64
	for j, id := range ids {
		switch {
		case !base[j]:
			keep[j] = false // the threshold rule drops it anyway
		case p.Share > 0 && resident[j] && !used[id] && norm[j] < p.Share:
			keep[j] = false
			extra += norm[j]
		case resident[j] || loaded[id]:
			keep[j] = true
		case p.Tau < 1 && norm[j] >= p.Tau:
			keep[j] = true
		default:
			keep[j] = false
			extra += norm[j]
		}
	}
	return extra
}

// BeginVerify marks the next forward as a speculative verify forward (row 0
// the last accepted token, rows 1.. drafts). With the draft-row policy off it
// changes nothing.
func (m *targetModel) BeginVerify() {
	if m.experts != nil {
		m.experts.verify.pending = true
	}
}

// RoughRows reports which rows of the last verify forward are rough (see
// draftRowPolicy); nil when the policy did not run.
func (m *targetModel) RoughRows() []bool {
	if m.experts == nil {
		return nil
	}
	return m.experts.verify.rough(m.experts.cfg.DraftRows)
}
