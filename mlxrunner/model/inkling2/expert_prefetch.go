package inkling2

import (
	"cmp"
	"container/list"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// Next-visit expert prefetch (PREFETCH-DESIGN.md). After a synced MoE visit
// (exact and threshold modes) the prefetcher predicts which experts the
// next visits will miss and reads them, at low priority, into a host-side
// staging pool. A later visit that misses a staged expert writes the staged
// bytes into its slot instead of reading them. Prefetch never changes
// residency, routing or the threshold decisions (a staged expert is still a
// miss), so the logits are those of the cache without prefetch.
//
// Predictors:
//   - router: visit v's un-normalized FFN input, normalized with visit v+d's
//     FFN norm, through v+d's router (sigmoid + bias), mean over rows. The
//     scores are evaluated with v's routing, so they add no CPU sync.
//   - cooc: online co-occurrence counts of visit v's and v+d's true routing,
//     P(b at v+d | a at v) summed over v's chosen experts; halved every
//     DecayTokens tokens; optional warm start from `trace_tools.py cooc`.
//   - both: the union of both top-N lists ranked by reciprocal-rank fusion.
//
// Each predictor's top-N is over all experts; resident experts are then left
// out. Fully resident layers never sync, so they neither predict nor update
// the counts.
type prefetchPredictor int

const (
	prefetchOff prefetchPredictor = iota
	prefetchRouter
	prefetchCooc
	prefetchBoth
	// prefetchTau is the router look-ahead per row: each row's predicted
	// top-k, normalized as the router normalizes them, and only the misses
	// whose predicted weight passes that row's fetch threshold (the target
	// visit's tau for the first row, the draft-row tau for a verify
	// forward's draft rows). Up to N experts per row, ranked by weight.
	prefetchTau
)

func (p prefetchPredictor) String() string {
	switch p {
	case prefetchRouter:
		return "router"
	case prefetchCooc:
		return "cooc"
	case prefetchBoth:
		return "both"
	case prefetchTau:
		return "tau"
	}
	return "off"
}

func (p prefetchPredictor) router() bool {
	return p == prefetchRouter || p == prefetchBoth || p == prefetchTau
}
func (p prefetchPredictor) cooc() bool { return p == prefetchCooc || p == prefetchBoth }

func parsePrefetchPredictor(s string) (prefetchPredictor, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "off", "0", "none", "false":
		return prefetchOff, nil
	case "router":
		return prefetchRouter, nil
	case "", "on", "1", "true", "tau":
		return prefetchTau, nil
	case "cooc":
		return prefetchCooc, nil
	case "both":
		return prefetchBoth, nil
	}
	return prefetchOff, fmt.Errorf("%s=%q: want off, router, cooc, both or tau", envPrefetch, s)
}

type prefetchConfig struct {
	Predictor prefetchPredictor
	// N bounds each predictor's guess per target visit. NSet records that N
	// was given (OLLAMA_INKLING_PREFETCH_N or an evaluation spec); otherwise
	// the cache picks it from the expert size (prefetchNFor).
	N    int
	NSet bool
	// Depth is the number of visits ahead that are predicted.
	Depth int
	// PoolBytes caps the staging pool (entries and free buffers).
	PoolBytes int64
	// CoocPath is a warm start for the co-occurrence counts.
	CoocPath string
	// DecayTokens halves the co-occurrence counts every this many tokens
	// (0: never).
	DecayTokens int
}

// Router look-ahead with 8 experts per visit won the real-weights comparison
// (2026-11-21, 1.5 GB budget, threshold weight 0.08): read wait 50.8 -> 30.4
// ms/token, 139 -> 120 ms/token, recall 75%, 45 wasted reads per token. N 16
// and the co-occurrence predictor wasted more reads than they saved.
//
// The per-row, threshold-aware look-ahead (tau) replaced it as the default on
// 2026-11-28 (2,320 MB, oQ4e): verify recall 0.25 -> 0.70, identical KLD,
// real chat +9% with OLLAMA_INKLING_SKIP_DROPPED (runs/NOTES-fast.md).
func defaultPrefetchConfig() prefetchConfig {
	return prefetchConfig{Predictor: prefetchTau, N: 8, Depth: 1, PoolBytes: 128e6, DecayTokens: 128}
}

// Each wrong guess costs one expert read, so larger experts want fewer
// guesses. oQ4e (2026-11-22, 4.5 MB experts, 2000 MB budget, threshold 0.08):
// N 4 ran as fast as N 8 (147 ms/token) with 390 instead of 593 MB read per
// token and 1.85 GB less MLX peak; N 12 was slower. oQ2.5e (2.5-3.5 MB) keeps 8.
const largeExpertBytes = 4e6

func prefetchNFor(meanExpertBytes float64) int {
	if meanExpertBytes > largeExpertBytes {
		return 4
	}
	return 8
}

func (p prefetchConfig) String() string {
	if p.Predictor == prefetchOff {
		return "off"
	}
	return fmt.Sprintf("%s:%d:%d", p.Predictor, p.N, p.Depth)
}

// PrefetchSetting is a prefetch configuration for offline evaluation
// (cmd/inkling-kld). Spec: off | router | cooc | both, optionally followed by
// ":N" and ":depth".
type PrefetchSetting struct{ cfg prefetchConfig }

func (p PrefetchSetting) String() string { return p.cfg.String() }

// ParsePrefetchSetting reads a spec; n and depth apply when the spec does not
// give them (0 keeps the defaults).
func ParsePrefetchSetting(spec string, n, depth int) (PrefetchSetting, error) {
	cfg := defaultPrefetchConfig()
	if n > 0 {
		cfg.N, cfg.NSet = n, true
	}
	if depth > 0 {
		cfg.Depth = depth
	}
	parts := strings.Split(strings.TrimSpace(spec), ":")
	var err error
	if cfg.Predictor, err = parsePrefetchPredictor(parts[0]); err != nil || parts[0] == "" {
		return PrefetchSetting{}, fmt.Errorf("prefetch %q: want off, router, cooc, both or tau[:N[:depth]]", spec)
	}
	if len(parts) > 3 || (cfg.Predictor == prefetchOff && len(parts) > 1) {
		return PrefetchSetting{}, fmt.Errorf("prefetch %q: want off, router, cooc, both or tau[:N[:depth]]", spec)
	}
	for i, dst := range []*int{&cfg.N, &cfg.Depth} {
		if len(parts) > i+1 {
			v, err := strconv.Atoi(parts[i+1])
			if err != nil || v < 1 {
				return PrefetchSetting{}, fmt.Errorf("prefetch %q: N and depth are integers >= 1", spec)
			}
			*dst = v
			if i == 0 {
				cfg.NSet = true
			}
		}
	}
	return PrefetchSetting{cfg: cfg}, nil
}

// SetExpertPrefetch switches the prefetch configuration (the pool size and
// the warm start stay as loaded) and resets the prefetch state.
func (m *targetModel) SetExpertPrefetch(p PrefetchSetting) error {
	if m.experts == nil {
		return fmt.Errorf("the Inkling2 SSD expert cache is off")
	}
	pf := m.experts.pf
	pf.reset()
	pool, warm, decay := pf.cfg.PoolBytes, pf.cfg.CoocPath, pf.cfg.DecayTokens
	n := pf.cfg.N
	pf.cfg = p.cfg
	pf.cfg.PoolBytes, pf.cfg.CoocPath, pf.cfg.DecayTokens = pool, warm, decay
	if !p.cfg.NSet {
		pf.cfg.N = n // the size-based default the cache picked at load
	}
	pf.pool.capacity = pool
	pf.reset()
	return nil
}

// Predictor indices of the recall counters.
const (
	recallRouter = iota
	recallCooc
	recallQueued
	recallKinds
)

// prefetchStats are the prefetch counters. Recall covers the visits that
// had a prediction: of their misses that were read (exact: all misses;
// threshold: the fetched ones), the share each predictor's set held, by
// count of distinct experts and by normalized routing mass.
type prefetchStats struct {
	Visits      uint64 // synced visits that predicted
	Predicted   uint64 // experts predicted (non-resident, after fusion)
	Queued      uint64 // prefetch reads queued
	Already     uint64 // predictions already staged or in flight
	PoolFull    uint64 // predictions skipped for want of pool space
	Cancelled   uint64 // queued prefetch reads cancelled (target visit passed)
	Takeovers   uint64 // queued prefetch reads an on-demand read took over
	StagedHits  uint64 // misses served from a finished prefetch read
	InflightHit uint64 // misses that waited for a running prefetch read
	Reads       uint64 // prefetch reads done
	Bytes       int64
	Wasted      uint64 // prefetch reads that left the pool unused

	RecallVisits  uint64
	RecallMisses  uint64
	RecallMass    float64
	RecallHits    [recallKinds]uint64
	RecallHitMass [recallKinds]float64
}

func (a prefetchStats) add(b prefetchStats, sign int) prefetchStats {
	u := func(x, y uint64) uint64 {
		if sign < 0 {
			return x - y
		}
		return x + y
	}
	f := float64(sign)
	a.Visits, a.Predicted, a.Queued, a.Already = u(a.Visits, b.Visits), u(a.Predicted, b.Predicted), u(a.Queued, b.Queued), u(a.Already, b.Already)
	a.PoolFull, a.Cancelled, a.Takeovers = u(a.PoolFull, b.PoolFull), u(a.Cancelled, b.Cancelled), u(a.Takeovers, b.Takeovers)
	a.StagedHits, a.InflightHit, a.Reads, a.Wasted = u(a.StagedHits, b.StagedHits), u(a.InflightHit, b.InflightHit), u(a.Reads, b.Reads), u(a.Wasted, b.Wasted)
	a.Bytes += int64(sign) * b.Bytes
	a.RecallVisits, a.RecallMisses = u(a.RecallVisits, b.RecallVisits), u(a.RecallMisses, b.RecallMisses)
	a.RecallMass += f * b.RecallMass
	for i := range recallKinds {
		a.RecallHits[i] = u(a.RecallHits[i], b.RecallHits[i])
		a.RecallHitMass[i] += f * b.RecallHitMass[i]
	}
	return a
}

// Recall returns a predictor's recall of the read misses, by count and by
// routing mass (NaN without data).
func (s prefetchStats) recall(kind int) (count, mass float64) {
	count, mass = math.NaN(), math.NaN()
	if s.RecallMisses > 0 {
		count = float64(s.RecallHits[kind]) / float64(s.RecallMisses)
	}
	if s.RecallMass > 0 {
		mass = s.RecallHitMass[kind] / s.RecallMass
	}
	return count, mass
}

// prefetchEvent describes one visit's prediction to a test hook.
type prefetchEvent struct {
	forward       uint64
	visit, target int
	layer         int        // target layer
	input         *mlx.Array // the visit's un-normalized FFN input
	router, cooc  []float32  // scores over all experts (nil when unused)
	queued        []int      // the final prediction, best first
}

type prefetchTarget struct {
	sets [recallKinds][]bool // per predictor: experts predicted for the visit
}

type prefetcher struct {
	c    *expertCache
	cfg  prefetchConfig
	pool *stagingPool
	cooc *coocTable
	warm *coocTable // warm start, copied into cooc at reset

	forward  uint64
	ffnInput *mlx.Array // current visit's un-normalized FFN input
	ids      [][]int32  // per plan visit: true top-k of the synced visits of this forward
	rows     []int
	targets  map[int]*prefetchTarget
	pending  []stageRequest
	tokens   int

	hook func(prefetchEvent)
}

type stageRequest struct {
	key    stageKey
	target int
}

func newPrefetcher(c *expertCache, cfg prefetchConfig) *prefetcher {
	return &prefetcher{c: c, cfg: cfg, pool: newStagingPool(c, cfg.PoolBytes), targets: map[int]*prefetchTarget{}}
}

// active reports whether visits predict.
func (p *prefetcher) active() bool {
	return p.cfg.Predictor != prefetchOff && p.c.cfg.Mode != expertModeFast && p.c.model != nil
}

// attach sizes the per-visit state and loads the warm start.
func (p *prefetcher) attach(m *targetModel) error {
	p.ids, p.rows = make([][]int32, len(m.plan)), make([]int, len(m.plan))
	if p.cfg.CoocPath != "" {
		warm, err := readCoocWarmStart(p.cfg.CoocPath, m.plan, p.c.experts, max(p.cfg.Depth, 1))
		if err != nil {
			return err
		}
		p.warm = warm
	}
	p.resetCooc()
	return nil
}

func (p *prefetcher) resetCooc() {
	p.cooc = newCoocTable(len(p.ids), max(p.cfg.Depth, 1), p.c.experts)
	if p.warm != nil {
		p.cooc.merge(p.warm)
	}
}

// reset cancels and waits for prefetch reads, empties the pool, restores the
// co-occurrence counts to the warm start and clears the counters.
func (p *prefetcher) reset() {
	p.pool.clear()
	p.pool.mu.Lock()
	p.pool.stats = prefetchStats{}
	p.pool.mu.Unlock()
	p.pending, p.ffnInput, p.tokens = nil, nil, 0
	clear(p.targets)
	clear(p.ids)
	if p.ids != nil {
		p.resetCooc()
	}
}

func (p *prefetcher) close() { p.pool.clear() }

// beginForward cancels the prefetch reads still queued from the previous
// forward; staged experts stay in the pool.
func (p *prefetcher) beginForward() {
	p.forward++
	p.pool.cancel(func(e *stagedEntry) bool { return true })
	p.pending, p.ffnInput = nil, nil
	clear(p.targets)
	clear(p.ids)
}

func (p *prefetcher) endForward(tokens int) {
	p.ffnInput = nil
	if p.cfg.DecayTokens <= 0 || p.cooc == nil || !p.cfg.Predictor.cooc() {
		return
	}
	p.tokens += tokens
	for p.tokens >= p.cfg.DecayTokens {
		p.tokens -= p.cfg.DecayTokens
		p.cooc.decay(0.5)
	}
}

// targetsOf lists the visits predicted from visit, with their layers.
func (p *prefetcher) targetsOf(visit int) []int {
	plan := p.c.model.plan
	var out []int
	for d := 1; d <= p.cfg.Depth && visit+d < len(plan); d++ {
		out = append(out, visit+d)
	}
	return out
}

func (p *prefetcher) wanted(target int) bool {
	s := p.c.layers[p.c.model.plan[target].layer]
	return s.resident < p.c.experts
}

// routerScores builds the router look-ahead scores ([experts] each, nil for
// targets not predicted) for the visits after visit. The caller evaluates
// them with the visit's routing.
func (p *prefetcher) routerScores(visit int) []*mlx.Array {
	if !p.active() || !p.cfg.Predictor.router() || p.ffnInput == nil {
		return nil
	}
	m := p.c.model
	targets := p.targetsOf(visit)
	out := make([]*mlx.Array, len(targets))
	for i, t := range targets {
		if !p.wanted(t) {
			continue
		}
		layer := &m.Layers[m.plan[t].layer]
		x := modelRMS(p.ffnInput, layer.feedForwardNorm(), m.config.NormEps).Reshape(-1, m.config.HiddenSize).AsType(mlx.DTypeFloat32)
		logits := mlx.Matmul(x, layer.FeedForward.Router.AsType(mlx.DTypeFloat32).Transpose(1, 0))
		if p.cfg.Predictor == prefetchTau {
			// [2*rows, experts]: each row's selection score, then its sigmoid
			// (the routing weights are the chosen sigmoids, normalized).
			out[i] = mlx.Concatenate([]*mlx.Array{routerSelection(logits, layer.FeedForward.Bias), logits.Sigmoid()}, 0)
			continue
		}
		out[i] = mlx.Mean(routerSelection(logits, layer.FeedForward.Bias), 0, false)
	}
	return out
}

// evalWith evaluates the visit's routing arrays together with the prefetch
// scores (one sync).
func evalWith(arrays []*mlx.Array, extra []*mlx.Array) {
	for _, a := range extra {
		if a != nil {
			arrays = append(arrays, a)
		}
	}
	mlx.Eval(arrays...)
}

// observe runs after a synced visit's routing is on the CPU and before its
// misses are read: it scores the predictions made for the visit, updates
// the co-occurrence counts and predicts the next visits. ids are the true
// top-k per row, w their weights, need the experts the visit uses and
// scores the router look-ahead values (evaluated).
func (p *prefetcher) observe(s *expertSlots, ids []int32, w []float32, rows int, need []int32, scores []*mlx.Array) {
	if !p.active() {
		return
	}
	c := p.c
	visit, k, e := c.visit, len(ids)/max(rows, 1), c.experts

	// Recall of the predictions for this visit.
	if t := p.targets[visit]; t != nil {
		mass := make([]float64, e)
		for row := range rows {
			var sum float64
			for j := range k {
				sum += float64(w[row*k+j])
			}
			for j := range k {
				mass[ids[row*k+j]] += float64(w[row*k+j]) / max(sum, 1e-30)
			}
		}
		st := prefetchStats{RecallVisits: 1}
		for _, x := range need {
			if s.expertSlot[x] >= 0 {
				continue
			}
			st.RecallMisses++
			st.RecallMass += mass[x]
			for kind, set := range t.sets {
				if set != nil && set[x] {
					st.RecallHits[kind]++
					st.RecallHitMass[kind] += mass[x]
				}
			}
		}
		p.pool.addStats(st)
		delete(p.targets, visit)
	}

	// Co-occurrence counts.
	if p.cfg.Predictor.cooc() {
		p.ids[visit], p.rows[visit] = slices.Clone(ids), rows
		for d := 1; d <= p.cooc.depth && d <= visit; d++ {
			if from := p.ids[visit-d]; from != nil && p.rows[visit-d] == rows {
				p.cooc.add(visit-d, d, from, ids, k)
			}
		}
	}

	// Predictions for the next visits.
	plan := c.model.plan
	for i, t := range p.targetsOf(visit) {
		if !p.wanted(t) {
			continue
		}
		ts := c.layers[plan[t].layer]
		skip := func(x int) bool {
			return ts.expertSlot[x] >= 0 || (ts == s && slices.Contains(need, int32(x)))
		}
		var router, cooc []float32
		var lists [2][]int
		var ranks [2][]int
		if p.cfg.Predictor == prefetchTau && i < len(scores) && scores[i] != nil {
			router = scores[i].Floats()
			lists[0] = p.tauList(router, t, k, skip)
		} else if p.cfg.Predictor.router() && i < len(scores) && scores[i] != nil {
			router = scores[i].Floats()
			lists[0], ranks[0] = topN(router, p.cfg.N, skip, false)
		}
		if p.cfg.Predictor.cooc() {
			cooc = make([]float32, e)
			if p.cooc.score(visit, t-visit, ids, cooc) {
				lists[1], ranks[1] = topN(cooc, p.cfg.N, skip, true)
			}
		}
		final := fuse(lists, ranks, p.cfg.N)
		target := p.targets[t]
		if target == nil {
			target = &prefetchTarget{}
			p.targets[t] = target
		}
		mark := func(kind int, ids []int, used bool) {
			if !used {
				return
			}
			if target.sets[kind] == nil {
				target.sets[kind] = make([]bool, e)
			}
			for _, x := range ids {
				target.sets[kind][x] = true
			}
		}
		mark(recallRouter, lists[0], router != nil)
		mark(recallCooc, lists[1], cooc != nil)
		mark(recallQueued, final, true)
		for _, x := range final {
			p.pending = append(p.pending, stageRequest{key: stageKey{plan[t].layer, x}, target: t})
		}
		p.pool.addStats(prefetchStats{Visits: 1, Predicted: uint64(len(final))})
		if p.hook != nil {
			p.hook(prefetchEvent{forward: p.forward, visit: visit, target: t, layer: plan[t].layer, input: p.ffnInput, router: router, cooc: cooc, queued: final})
		}
	}
	p.ffnInput = nil
}

// tauList is the tau predictor's list for target visit t from the
// look-ahead scores ([2*rows, experts], see routerScores): per row, the
// predicted top-k by selection score, each weight its sigmoid over the sum
// of the k sigmoids; the experts skip does not leave out whose weight passes
// the row's fetch threshold, at most N per row, by weight (max over rows).
func (p *prefetcher) tauList(scores []float32, t, k int, skip func(int) bool) []int {
	e := p.c.experts
	rows := len(scores) / (2 * e)
	if rows < 1 || k < 1 || k > e {
		return nil
	}
	policy := p.c.cfg.Threshold.at(t)
	if policy.Rule != thresholdWeight {
		return topNRows(scores[:rows*e], rows, e, p.cfg.N, skip)
	}
	draft := p.c.cfg.DraftRows
	best := map[int]float64{}
	order := make([]int, e)
	var picked []int
	for row := range rows {
		sel, sig := scores[row*e:(row+1)*e], scores[(rows+row)*e:(rows+row+1)*e]
		for x := range order {
			order[x] = x
		}
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(sel[b], sel[a]) })
		var sum float64
		for _, x := range order[:k] {
			sum += float64(sig[x])
		}
		tau := policy.Tau
		if row > 0 && p.c.verify.on && draft.On {
			tau = max(tau, draft.Tau)
		}
		picked = picked[:0]
		for _, x := range order[:k] {
			w := float64(sig[x]) / max(sum, 1e-30)
			if skip(x) || (tau > 0 && (tau >= 1 || w < tau)) {
				continue
			}
			picked = append(picked, x)
		}
		slices.SortStableFunc(picked, func(a, b int) int {
			return cmp.Compare(float64(sig[b]), float64(sig[a]))
		})
		for _, x := range picked[:min(len(picked), p.cfg.N)] {
			w := float64(sig[x]) / max(sum, 1e-30)
			best[x] = max(best[x], w)
		}
	}
	out := make([]int, 0, len(best))
	for x := range best {
		out = append(out, x)
	}
	slices.SortFunc(out, func(a, b int) int {
		if c := cmp.Compare(best[b], best[a]); c != 0 {
			return c
		}
		return cmp.Compare(a, b)
	})
	return out
}

// topNRows is the union of each row's top n by score, for rules other than
// the weight threshold.
func topNRows(scores []float32, rows, e, n int, skip func(int) bool) []int {
	seen := map[int]bool{}
	var out []int
	for row := range rows {
		list, _ := topN(scores[row*e:(row+1)*e], n, skip, false)
		for _, x := range list {
			if !seen[x] {
				seen[x] = true
				out = append(out, x)
			}
		}
	}
	return out
}

// topN returns the top n experts by score (ties to the lower id) without
// the skipped ones, and every expert's rank among all experts. positive
// leaves out zero scores.
func topN(scores []float32, n int, skip func(int) bool, positive bool) (list, rank []int) {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
	rank = make([]int, len(scores))
	for r, x := range order {
		rank[x] = r
	}
	for _, x := range order[:min(n, len(order))] {
		if (positive && scores[x] <= 0) || skip(x) {
			continue
		}
		list = append(list, x)
	}
	return list, rank
}

// fuse ranks the union of the predictors' lists by reciprocal-rank fusion
// (each list's rank among all experts) and keeps the best n.
func fuse(lists [2][]int, ranks [2][]int, n int) []int {
	if lists[1] == nil {
		return lists[0]
	}
	if lists[0] == nil {
		return lists[1]
	}
	score := map[int]float64{}
	var union []int
	for i, l := range lists {
		for _, x := range l {
			if _, ok := score[x]; !ok {
				union = append(union, x)
			}
			score[x] += 1 / float64(60+ranks[i][x])
		}
	}
	slices.SortStableFunc(union, func(a, b int) int {
		if c := cmp.Compare(score[b], score[a]); c != 0 {
			return c
		}
		return cmp.Compare(a, b)
	})
	return union[:min(n, len(union))]
}

// flush queues the predictions of the current visit, after the visit's own
// reads were submitted, and cancels the queued prefetch reads for visits
// that already ran.
func (p *prefetcher) flush() {
	visit, forward := p.c.visit, p.forward
	p.pool.cancel(func(e *stagedEntry) bool { return e.forward != forward || e.target <= visit })
	if len(p.pending) == 0 {
		return
	}
	for _, r := range p.pending {
		p.pool.prefetch(r.key, forward, r.target)
	}
	p.pending = p.pending[:0]
}

// fetchedExpert is one missing expert's bytes for a slot write.
type fetchedExpert struct {
	parts  [expertParts][]byte
	buf    []byte
	staged *stagedEntry
	// prefetched marks a direct-slot fetch served by the staging pool
	// (its entry is already released).
	prefetched bool
}

// fetchInto is fetchExperts writing straight into dsts, one expert's six
// part views each (its slot in the banks): on-demand reads land there, and a
// staged expert is copied there from the pool. The returned entries hold
// nothing to release.
func (c *expertCache) fetchInto(layer int, missing []int, dsts [][expertParts][]byte) ([]fetchedExpert, error) {
	out := make([]fetchedExpert, len(missing))
	errs := make([]error, len(missing))
	var wg sync.WaitGroup
	read := func(i int) {
		wg.Add(1)
		c.store.submit(layer, missing[i], dsts[i], func(err error) {
			errs[i] = err
			wg.Done()
		})
	}
	var staged []*stagedEntry
	for i, e := range missing {
		out[i] = fetchedExpert{parts: dsts[i]}
		st := c.pf.pool.take(stageKey{layer, e})
		staged = append(staged, st)
		if st == nil {
			read(i)
		}
	}
	c.pf.flush()
	for i, st := range staged {
		if st == nil {
			continue
		}
		<-st.done
		if st.err != nil {
			c.pf.pool.release(st)
			read(i)
			continue
		}
		for p, src := range c.store.split(layer, st.buf) {
			copy(dsts[i][p], src)
		}
		c.pf.pool.release(st)
		out[i].prefetched = true
	}
	wg.Wait()
	return out, errors.Join(errs...)
}

// fetchExperts returns the bytes of missing experts of a layer: staged
// prefetches (finished, running or still queued, which are taken over) and
// on-demand reads for the rest. The current visit's predictions are queued
// right after the on-demand reads.
func (c *expertCache) fetchExperts(layer int, missing []int) ([]fetchedExpert, error) {
	out := make([]fetchedExpert, len(missing))
	errs := make([]error, len(missing))
	var wg sync.WaitGroup
	size := c.store.layers[layer].bytes()
	for i, e := range missing {
		if staged := c.pf.pool.take(stageKey{layer, e}); staged != nil {
			out[i] = fetchedExpert{parts: c.store.split(layer, staged.buf), staged: staged}
			continue
		}
		buf := c.buffer(size)
		out[i] = fetchedExpert{parts: c.store.split(layer, buf), buf: buf}
		wg.Add(1)
		c.store.submit(layer, e, out[i].parts, func(err error) {
			errs[i] = err
			wg.Done()
		})
	}
	c.pf.flush()
	for i := range out {
		st := out[i].staged
		if st == nil {
			continue
		}
		<-st.done
		if st.err != nil {
			// Read it again on demand.
			c.pf.pool.release(st)
			buf := c.buffer(size)
			out[i] = fetchedExpert{parts: c.store.split(layer, buf), buf: buf}
			wg.Add(1)
			c.store.submit(layer, missing[i], out[i].parts, func(err error) {
				errs[i] = err
				wg.Done()
			})
		}
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			for _, f := range out {
				c.releaseFetched(f)
			}
			return nil, err
		}
	}
	return out, nil
}

func (c *expertCache) releaseFetched(f fetchedExpert) {
	switch {
	case f.staged != nil:
		c.pf.pool.release(f.staged)
	case f.buf != nil:
		c.release(f.buf)
	}
}

type stageKey struct{ layer, expert int }

type stageState int

const (
	stageQueued stageState = iota
	stageReading
	stageReady
	stageCancelled
)

// stagedEntry is one expert in the staging pool. An entry leaves the pool
// when an on-demand read takes it (taken), when it is evicted or cancelled.
type stagedEntry struct {
	key     stageKey
	buf     []byte
	state   stageState
	taken   bool
	err     error
	done    chan struct{} // closed when the read finished
	forward uint64        // forward and plan visit it was predicted for
	target  int
	elem    *list.Element
	job     *expertLowJob
}

// stagingPool is the host-side LRU of prefetched experts. Its capacity
// counts every buffer it holds: entries, buffers lent to slot writes and
// free buffers.
type stagingPool struct {
	c        *expertCache
	mu       sync.Mutex
	capacity int64
	used     int64
	entries  map[stageKey]*stagedEntry
	lru      list.List // front: most recent
	free     map[int64][][]byte
	stats    prefetchStats
}

func newStagingPool(c *expertCache, capacity int64) *stagingPool {
	return &stagingPool{c: c, capacity: capacity, entries: map[stageKey]*stagedEntry{}, free: map[int64][][]byte{}}
}

func (p *stagingPool) addStats(s prefetchStats) {
	p.mu.Lock()
	p.stats = p.stats.add(s, 1)
	p.mu.Unlock()
}

func (p *stagingPool) snapshot() prefetchStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.stats
}

// remove takes an entry out of the map; mu is held.
func (p *stagingPool) remove(e *stagedEntry) {
	if e.elem != nil {
		p.lru.Remove(e.elem)
		e.elem = nil
	}
	delete(p.entries, e.key)
}

// recycle returns a buffer to the free list; mu is held.
func (p *stagingPool) recycle(buf []byte) {
	if buf != nil {
		p.free[int64(len(buf))] = append(p.free[int64(len(buf))], buf)
	}
}

// drop gives a buffer up; mu is held.
func (p *stagingPool) drop(buf []byte) { p.used -= int64(len(buf)) }

// allocate returns a buffer of size bytes, evicting free buffers of other
// sizes and the least recently staged finished entries; nil when the pool is
// full of reads in progress. mu is held.
func (p *stagingPool) allocate(size int64) []byte {
	if l := p.free[size]; len(l) != 0 {
		buf := l[len(l)-1]
		p.free[size] = l[:len(l)-1]
		return buf
	}
	for p.used+size > p.capacity {
		if p.dropFree() {
			continue
		}
		victim := p.lru.Back()
		for victim != nil && victim.Value.(*stagedEntry).state != stageReady {
			victim = victim.Prev()
		}
		if victim == nil {
			return nil
		}
		e := victim.Value.(*stagedEntry)
		p.remove(e)
		if e.err == nil {
			p.stats.Wasted++
		}
		if int64(len(e.buf)) == size {
			return e.buf
		}
		p.drop(e.buf)
	}
	p.used += size
	return make([]byte, size)
}

func (p *stagingPool) dropFree() bool {
	for size, l := range p.free {
		if len(l) != 0 {
			p.drop(l[len(l)-1])
			p.free[size] = l[:len(l)-1]
			return true
		}
	}
	return false
}

// prefetch queues a low-priority read of key for a target visit, unless it
// is staged or in flight already.
func (p *stagingPool) prefetch(key stageKey, forward uint64, target int) {
	store := p.c.store
	p.mu.Lock()
	if e, ok := p.entries[key]; ok {
		p.lru.MoveToFront(e.elem)
		if e.state == stageQueued {
			e.forward, e.target = forward, target
		}
		p.stats.Already++
		p.mu.Unlock()
		return
	}
	buf := p.allocate(store.layers[key.layer].bytes())
	if buf == nil {
		p.stats.PoolFull++
		p.mu.Unlock()
		return
	}
	e := &stagedEntry{key: key, buf: buf, state: stageQueued, done: make(chan struct{}), forward: forward, target: target}
	e.elem = p.lru.PushFront(e)
	p.entries[key] = e
	e.job = &expertLowJob{
		expertReadJob: expertReadJob{layer: key.layer, expert: key.expert, dst: store.split(key.layer, buf), done: func(err error) { p.readDone(e, err) }},
		start:         func() bool { return p.start(e) },
	}
	p.stats.Queued++
	p.mu.Unlock()
	store.submitLow(e.job)
}

func (p *stagingPool) start(e *stagedEntry) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if e.state != stageQueued {
		return false
	}
	e.state = stageReading
	return true
}

func (p *stagingPool) readDone(e *stagedEntry, err error) {
	p.mu.Lock()
	e.err, e.state = err, stageReady
	if err == nil {
		p.stats.Reads++
		p.stats.Bytes += int64(len(e.buf))
	}
	if err != nil && !e.taken {
		p.remove(e)
		p.recycle(e.buf)
	}
	p.mu.Unlock()
	close(e.done)
}

// take hands a staged expert to an on-demand read: finished, running (wait
// for done) or queued, which becomes an on-demand read into its buffer. nil
// when the expert is not staged.
func (p *stagingPool) take(key stageKey) *stagedEntry {
	p.mu.Lock()
	e, ok := p.entries[key]
	if !ok {
		p.mu.Unlock()
		return nil
	}
	p.remove(e)
	e.taken = true
	takeover := false
	switch e.state {
	case stageReady:
		p.stats.StagedHits++
	case stageReading:
		p.stats.InflightHit++
	case stageQueued:
		e.state = stageReading
		p.stats.Takeovers++
		takeover = true
	}
	p.mu.Unlock()
	if takeover {
		p.c.store.removeLow(e.job)
		p.c.store.submit(key.layer, key.expert, e.job.dst, func(err error) {
			p.mu.Lock()
			e.err, e.state = err, stageReady
			p.mu.Unlock()
			close(e.done)
		})
	}
	return e
}

// state (tests) is an entry's state, stageCancelled when it is not staged.
func (p *stagingPool) state(key stageKey) stageState {
	p.mu.Lock()
	defer p.mu.Unlock()
	if e, ok := p.entries[key]; ok {
		return e.state
	}
	return stageCancelled
}

// busy (tests) reports whether a prefetch read is running.
func (p *stagingPool) busy() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, e := range p.entries {
		if e.state == stageReading {
			return true
		}
	}
	return false
}

// release returns a taken entry's buffer after its slot write.
func (p *stagingPool) release(e *stagedEntry) {
	p.mu.Lock()
	p.recycle(e.buf)
	e.buf = nil
	p.mu.Unlock()
}

// cancel drops the queued (not started) entries that match.
func (p *stagingPool) cancel(match func(*stagedEntry) bool) {
	p.mu.Lock()
	var jobs []*expertLowJob
	for _, e := range p.entries {
		if e.state == stageQueued && match(e) {
			e.state = stageCancelled
			p.remove(e)
			p.recycle(e.buf)
			e.buf = nil
			jobs = append(jobs, e.job)
			p.stats.Cancelled++
		}
	}
	p.mu.Unlock()
	for _, j := range jobs {
		p.c.store.removeLow(j)
	}
}

// clear cancels the queued reads, waits for the running ones and empties
// the pool, giving every buffer up.
func (p *stagingPool) clear() {
	p.cancel(func(*stagedEntry) bool { return true })
	p.mu.Lock()
	var running []*stagedEntry
	for _, e := range p.entries {
		if e.state == stageReading {
			running = append(running, e)
		}
	}
	p.mu.Unlock()
	for _, e := range running {
		<-e.done
	}
	p.mu.Lock()
	for _, e := range p.entries {
		if e.err == nil {
			p.stats.Wasted++
		}
		p.remove(e)
		p.drop(e.buf)
	}
	for size, l := range p.free {
		for _, buf := range l {
			p.drop(buf)
		}
		delete(p.free, size)
	}
	p.mu.Unlock()
}

// coocTable holds, per plan visit v and distance d, how often expert b was
// chosen at visit v+d after expert a at v (same token row), and how often a
// was counted.
type coocTable struct {
	visits, depth, experts int
	count                  [][]float32 // [v*depth+d-1]: experts*experts, nil until used
	occ                    [][]float32 // [v*depth+d-1]: experts
}

func newCoocTable(visits, depth, experts int) *coocTable {
	return &coocTable{visits: visits, depth: depth, experts: experts,
		count: make([][]float32, visits*depth), occ: make([][]float32, visits*depth)}
}

func (t *coocTable) slot(v, d int) int { return v*t.depth + d - 1 }

func (t *coocTable) ensure(i int) {
	if t.count[i] == nil {
		t.count[i] = make([]float32, t.experts*t.experts)
		t.occ[i] = make([]float32, t.experts)
	}
}

// add counts the rows of visit v (from) against those of visit v+d (to).
func (t *coocTable) add(v, d int, from, to []int32, k int) {
	i := t.slot(v, d)
	t.ensure(i)
	count, occ, e := t.count[i], t.occ[i], t.experts
	for row := 0; row+k <= len(from) && row+k <= len(to); row += k {
		for _, a := range from[row : row+k] {
			occ[a]++
			for _, b := range to[row : row+k] {
				count[int(a)*e+int(b)]++
			}
		}
	}
}

// score adds P(b at v+d | a at v) over the routes of ids into out; false
// when the table has no data for them.
func (t *coocTable) score(v, d int, ids []int32, out []float32) bool {
	if d > t.depth {
		return false
	}
	i := t.slot(v, d)
	if t.count[i] == nil {
		return false
	}
	count, occ, e := t.count[i], t.occ[i], t.experts
	found := false
	for _, a := range ids {
		if occ[a] <= 0 {
			continue
		}
		found = true
		inv := 1 / occ[a]
		row := count[int(a)*e : int(a+1)*e]
		for b, n := range row {
			out[b] += n * inv
		}
	}
	return found
}

func (t *coocTable) decay(f float32) {
	for i := range t.count {
		for j := range t.count[i] {
			t.count[i][j] *= f
		}
		for j := range t.occ[i] {
			t.occ[i][j] *= f
		}
	}
}

func (t *coocTable) clone() *coocTable {
	n := newCoocTable(t.visits, t.depth, t.experts)
	for i := range t.count {
		n.count[i], n.occ[i] = slices.Clone(t.count[i]), slices.Clone(t.occ[i])
	}
	return n
}

// merge adds another table's counts for the distances both hold.
func (t *coocTable) merge(o *coocTable) {
	for v := range min(t.visits, o.visits) {
		for d := 1; d <= min(t.depth, o.depth); d++ {
			src := o.slot(v, d)
			if o.count[src] == nil {
				continue
			}
			dst := t.slot(v, d)
			t.ensure(dst)
			for j, n := range o.count[src] {
				t.count[dst][j] += n
			}
			for j, n := range o.occ[src] {
				t.occ[dst][j] += n
			}
		}
	}
}

// coocFile is the warm start written by `trace_tools.py cooc`.
type coocFile struct {
	Version int             `json:"version"`
	Experts int             `json:"experts"`
	TopK    int             `json:"top_k"`
	Depth   int             `json:"depth"`
	Tokens  int             `json:"tokens"`
	Visits  []coocFileVisit `json:"visits"`
}

type coocFileVisit struct {
	Visit int          `json:"visit"`
	Layer int          `json:"layer"`
	Pass  int          `json:"pass"`
	D     int          `json:"d"`
	Occ   []float64    `json:"occ"`
	Pairs [][3]float64 `json:"pairs"` // a, b, count
}

func readCoocWarmStart(path string, plan []layerVisit, experts, depth int) (*coocTable, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", envPrefetchCooc, err)
	}
	var f coocFile
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, fmt.Errorf("%s %s: %w", envPrefetchCooc, path, err)
	}
	if f.Version != 1 || f.Experts != experts {
		return nil, fmt.Errorf("%s %s: version %d for %d experts, want version 1 for %d", envPrefetchCooc, path, f.Version, f.Experts, experts)
	}
	t := newCoocTable(len(plan), max(depth, f.Depth), experts)
	for _, v := range f.Visits {
		if v.Visit < 0 || v.Visit >= len(plan) || plan[v.Visit].layer != v.Layer || plan[v.Visit].pass != v.Pass {
			return nil, fmt.Errorf("%s %s: visit %d (layer %d pass %d) does not match the model's plan", envPrefetchCooc, path, v.Visit, v.Layer, v.Pass)
		}
		if v.D < 1 || v.D > t.depth || len(v.Occ) != experts {
			return nil, fmt.Errorf("%s %s: visit %d: distance %d or %d occurrence counts", envPrefetchCooc, path, v.Visit, v.D, len(v.Occ))
		}
		i := t.slot(v.Visit, v.D)
		t.ensure(i)
		for a, n := range v.Occ {
			t.occ[i][a] += float32(n)
		}
		for _, pair := range v.Pairs {
			a, b := int(pair[0]), int(pair[1])
			if a < 0 || a >= experts || b < 0 || b >= experts {
				return nil, fmt.Errorf("%s %s: visit %d: expert pair %v", envPrefetchCooc, path, v.Visit, pair)
			}
			t.count[i][a*experts+b] += float32(pair[2])
		}
	}
	return t, nil
}
