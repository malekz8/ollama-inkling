package inkling2

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
)

// The threshold mode routes like the model (its true top-k) and reads a
// chosen expert that is not resident only when it matters enough for that
// token; otherwise the route is dropped (weight 0). Weights in the rules are
// the model's normalized top-k weights: the softmax over the chosen experts,
// before route_scale, so the k weights of a token sum to 1.
type thresholdRule int

const (
	// thresholdWeight fetches a missing expert whose weight is >= tau.
	thresholdWeight thresholdRule = iota
	// thresholdMass fetches missing experts, heaviest first, until the kept
	// mass (resident + fetched) reaches 1 - tau.
	thresholdMass
	// thresholdRank fetches a missing expert whose rank by weight in the
	// token's top-k is < r (rank 0 is the heaviest).
	thresholdRank
)

func (r thresholdRule) String() string {
	switch r {
	case thresholdMass:
		return "mass"
	case thresholdRank:
		return "rank"
	}
	return "weight"
}

type thresholdPolicy struct {
	Rule thresholdRule
	// Tau is the weight or mass threshold in [0, 1], or the rank r.
	Tau float64
	// Renorm scales the kept weights of a token with dropped routes back to
	// the token's full routing mass (as the fast mode's drop-renorm).
	Renorm bool
	// Visits overrides Tau per plan visit (NaN keeps Tau); nil is one tau
	// for every visit. Written as +vA-B=tau options (parseVisitTaus).
	Visits []float64
}

// at returns the policy of plan visit v.
func (p thresholdPolicy) at(v int) thresholdPolicy {
	if v >= 0 && v < len(p.Visits) && !math.IsNaN(p.Visits[v]) {
		p.Tau = p.Visits[v]
	}
	return p
}

// parseVisitTaus reads per-visit taus such as "v6-17=0.12+v18=0.05" (or
// without the v), each a visit or an inclusive range of plan visits.
func parseVisitTaus(spec string) ([]float64, error) {
	var out []float64
	for _, item := range strings.FieldsFunc(spec, func(r rune) bool { return r == '+' || r == ';' || r == ' ' }) {
		item = strings.TrimPrefix(item, "v")
		rng, val, ok := strings.Cut(item, "=")
		if !ok {
			return nil, fmt.Errorf("visit tau %q: want A-B=tau", item)
		}
		tau, err := strconv.ParseFloat(val, 64)
		if err != nil || math.IsNaN(tau) || tau < 0 {
			return nil, fmt.Errorf("visit tau %q: want a number >= 0", item)
		}
		a, b, isRange := strings.Cut(rng, "-")
		from, err := strconv.Atoi(a)
		to := from
		if err == nil && isRange {
			to, err = strconv.Atoi(b)
		}
		if err != nil || from < 0 || to < from || to >= maxLayerCount {
			return nil, fmt.Errorf("visit tau %q: want visits A-B with 0 <= A <= B < %d", item, maxLayerCount)
		}
		for len(out) <= to {
			out = append(out, math.NaN())
		}
		for v := from; v <= to; v++ {
			out[v] = tau
		}
	}
	return out, nil
}

// visitTausString writes Visits back as +vA-B=tau runs.
func visitTausString(visits []float64) string {
	var b strings.Builder
	for v := 0; v < len(visits); {
		if math.IsNaN(visits[v]) {
			v++
			continue
		}
		end := v
		for end+1 < len(visits) && visits[end+1] == visits[v] {
			end++
		}
		b.WriteString("+v" + strconv.Itoa(v))
		if end > v {
			b.WriteString("-" + strconv.Itoa(end))
		}
		b.WriteString("=" + strconv.FormatFloat(visits[v], 'g', -1, 64))
		v = end + 1
	}
	return b.String()
}

// defaultThresholdPolicy is a placeholder until the KLD sweep calibrates it.
// The default is the knee of the real-weights KLD sweep (2026-11-21, 2 GB
// budget): 37% fewer fetches than exact, mean KLD 0.006 nats, NLL unchanged.
var defaultThresholdPolicy = thresholdPolicy{Rule: thresholdWeight, Tau: 0.08}

func (p thresholdPolicy) String() string {
	s := p.Rule.String() + ":" + strconv.FormatFloat(p.Tau, 'g', -1, 64)
	if p.Renorm {
		s += ":renorm"
	}
	return s + visitTausString(p.Visits)
}

func parseThresholdPolicy(rule, tau, renorm string) (thresholdPolicy, error) {
	p := defaultThresholdPolicy
	switch strings.ToLower(strings.TrimSpace(rule)) {
	case "":
	case "weight":
		p.Rule = thresholdWeight
	case "mass":
		p.Rule = thresholdMass
	case "rank":
		p.Rule = thresholdRank
	default:
		return p, fmt.Errorf("%s=%q: want weight, mass or rank", envThresholdRule, rule)
	}
	if rule != "" && tau == "" && p.Rule == thresholdRank {
		p.Tau = 2
	}
	if tau != "" {
		v, err := strconv.ParseFloat(strings.TrimSpace(tau), 64)
		if err != nil || math.IsNaN(v) || v < 0 {
			return p, fmt.Errorf("%s=%q: want a number >= 0", envThreshold, tau)
		}
		p.Tau = v
	}
	if p.Rule == thresholdRank && p.Tau != math.Trunc(p.Tau) {
		return p, fmt.Errorf("%s=%q: the rank rule wants an integer", envThreshold, tau)
	}
	switch strings.TrimSpace(renorm) {
	case "", "0", "false":
	case "1", "true":
		p.Renorm = true
	default:
		return p, fmt.Errorf("%s=%q: want 0 or 1", envThresholdRenorm, renorm)
	}
	return p, nil
}

// fetch decides for one token which missing routes are read: weights are the
// token's normalized top-k weights and resident tells which of its chosen
// experts are resident. tau 0 (weight, mass) or r >= k fetches every missing
// expert (exact routing); tau >= 1 or r 0 fetches none (the fast mode's drop).
func (p thresholdPolicy) fetch(weights []float64, resident []bool, fetch []bool) {
	clear(fetch)
	switch p.Rule {
	case thresholdWeight:
		for k, w := range weights {
			fetch[k] = !resident[k] && (p.Tau <= 0 || (p.Tau < 1 && w >= p.Tau))
		}
	case thresholdMass:
		if p.Tau >= 1 {
			return
		}
		var kept float64
		var missing []int
		for k, w := range weights {
			if resident[k] {
				kept += w
			} else {
				missing = append(missing, k)
			}
		}
		slices.SortStableFunc(missing, func(a, b int) int { return cmp.Compare(weights[b], weights[a]) })
		for _, k := range missing {
			if p.Tau > 0 && kept >= 1-p.Tau {
				break
			}
			fetch[k] = true
			kept += weights[k]
		}
	case thresholdRank:
		for k := range weights {
			if resident[k] {
				continue
			}
			rank := 0
			for j, w := range weights {
				if w > weights[k] || (w == weights[k] && j < k) {
					rank++
				}
			}
			fetch[k] = float64(rank) < p.Tau
		}
	}
}

// thresholdForward is exactForward with the policy applied per token row:
// the visit reads the union of the experts its rows keep, and dropped routes
// run with weight 0 on slot 0, as in the fast mode's drop. When nothing is
// dropped the computation is exactForward's.
func (s *expertSlots) thresholdForward(e routedExperts, flat, selection, logits *mlx.Array, pass int, grouped bool) *mlx.Array {
	c := s.cache
	indices, weights := routeFromSelection(selection, logits, e.topK, e.routeScale)
	s.event(pass, false, logits, selection, indices)
	if c.wantDelta() {
		c.addDelta(s, pass, false, indices, weights, nil)
	}
	idArray, weightArray := indices.AsType(mlx.DTypeInt32), weights.AsType(mlx.DTypeFloat32)
	// The prefetch look-ahead scores ride on the routing sync.
	scores := c.pf.routerScores(c.visit)
	syncStart := time.Now()
	evalWith([]*mlx.Array{idArray, weightArray}, scores)
	defer c.hostDone(c.syncDone(syncStart))
	ids, w := idArray.Ints(), weightArray.Floats()
	rows, k := flat.Dim(0), e.topK
	policy := c.cfg.Threshold.at(c.visit)

	keep := make([]bool, len(ids))
	resident := make([]bool, len(ids))
	norm := make([]float64, k)
	fetch := make([]bool, k)
	misses, dropped := 0, 0
	var droppedMass float64
	// Speculative verify forward with the draft-row policy (expert_draft_rows.go):
	// rows after the first reuse what earlier rows read.
	verify := c.verify.on && len(c.verify.extra) == rows
	var loaded, used map[int32]bool
	var base []bool
	if verify {
		c.verify.visits++
		loaded, used = map[int32]bool{}, map[int32]bool{}
		base = make([]bool, k)
	}
	for row := range rows {
		var sum float64
		for j := range k {
			sum += float64(w[row*k+j])
		}
		for j := range k {
			p := row*k + j
			norm[j] = float64(w[p]) / max(sum, 1e-30)
			resident[p] = s.expertSlot[ids[p]] >= 0
		}
		policy.fetch(norm, resident[row*k:(row+1)*k], fetch)
		for j := range k {
			p := row*k + j
			keep[p] = resident[p] || fetch[j]
		}
		if verify && row > 0 {
			copy(base, keep[row*k:(row+1)*k])
			c.verify.extra[row] += draftKeep(c.cfg.DraftRows, ids[row*k:(row+1)*k], norm, resident[row*k:(row+1)*k], base, loaded, used, keep[row*k:(row+1)*k])
		}
		for j := range k {
			p := row*k + j
			if verify && keep[p] {
				used[ids[p]] = true
				if !resident[p] {
					loaded[ids[p]] = true
				}
			}
			if !resident[p] {
				misses++
			}
			if !keep[p] {
				dropped++
				droppedMass += norm[j]
			}
		}
	}
	c.countRoutes(len(ids), misses)
	c.countDropped(dropped, droppedMass)
	c.clock++
	if c.trace != nil {
		c.trace.add(s.layer, pass, false, ids, w, resident, keep)
	}

	var need []int32
	for p, id := range ids {
		if keep[p] {
			need = append(need, id)
		}
	}
	slices.Sort(need)
	need = slices.Compact(need)
	c.events.visit(s, pass, rows, ids, w, keep, need, misses, dropped)
	c.pf.observe(s, ids, w, rows, need, scores)
	if !grouped && c.cfg.Overlap && misses > 0 && s.fits(need) {
		kept := weights
		if dropped != 0 {
			mask := make([]float32, len(ids))
			for p := range keep {
				if keep[p] {
					mask[p] = 1
				}
			}
			kept = mlx.Mul(weights, mlx.FromValues(mask, rows, k))
			if c.cfg.Threshold.Renorm {
				total := mlx.Sum(weights, -1, true)
				left := mlx.Maximum(mlx.Sum(kept, -1, true), mlx.MulScalar(total, 1e-3))
				kept = mlx.Mul(kept, mlx.Div(total, left))
			}
		}
		if out := s.overlapped(e, flat, kept, ids, keep, resident, need); out != nil {
			return out
		}
	}
	if dropped == 0 {
		if s.fits(need) {
			s.load(need)
			return e.combine(flat, s.slotArray(ids, rows, k, nil), weights, grouped)
		}
		return s.segmented(e, flat, weights, ids, need, grouped)
	}

	mask := make([]float32, len(ids))
	for p := range keep {
		if keep[p] {
			mask[p] = 1
		}
	}
	kept := mlx.Mul(weights, mlx.FromValues(mask, rows, k))
	if c.cfg.Threshold.Renorm {
		total := mlx.Sum(weights, -1, true)
		left := mlx.Maximum(mlx.Sum(kept, -1, true), mlx.MulScalar(total, 1e-3))
		kept = mlx.Mul(kept, mlx.Div(total, left))
	}
	if !grouped && c.cfg.SkipDropped && len(need) != 0 {
		if s.fits(need) {
			s.load(need)
			return s.keptOutputs(e, flat, kept, ids, keep)
		}
		return s.segmentedKept(e, flat, kept, ids, keep, need)
	}
	if s.fits(need) {
		s.load(need)
		return e.combine(flat, s.slotArray(ids, rows, k, keep), kept, grouped)
	}
	// A dropped route joins a kept expert's segment with weight 0, so it adds
	// nothing; need is not empty here, or it would fit.
	routed := slices.Clone(ids)
	for p := range routed {
		if !keep[p] {
			routed[p] = need[0]
		}
	}
	return s.segmented(e, flat, kept, routed, need, grouped)
}

// slotArray maps routed experts to their slots; routes that keep marks false
// go to slot 0 (their weight is 0).
func (s *expertSlots) slotArray(ids []int32, rows, k int, keep []bool) *mlx.Array {
	slotIDs := make([]uint32, len(ids))
	for p, id := range ids {
		if keep == nil || keep[p] {
			slotIDs[p] = uint32(s.expertSlot[id])
		}
	}
	return mlx.FromValues(slotIDs, rows, k)
}
