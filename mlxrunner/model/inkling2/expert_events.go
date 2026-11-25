package inkling2

import (
	"cmp"
	"log/slog"
	"math/bits"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
)

// The expert event feed (OLLAMA_INKLING_EXPERT_EVENTS, on by default) keeps
// what the SSD expert cache did at every MoE visit of the last
// expertEventsForwards decode forwards, for a live view of the experts
// (GET /v1/inkling/experts on the runner, /api/inkling/experts on the
// server; schema in EXPERT-EVENTS.md). Prefill forwards only add to totals.
//
// The model goroutine builds each forward's records without a lock and
// commits them under the ring's mutex when the forward ends; readers copy.
// Recording reads nothing back from the GPU that the visit does not read
// already, except at fully resident layers of a decode forward, where it
// evaluates the routing (the results are unchanged, as with the route
// trace). Fast mode records no visits.
//
// Nobody watching, nothing recorded: decode visits are recorded only while a
// reader has asked for the feed within the last expertEventsIdle (the studio
// polls several times a second while its Experts panel is open). Until then,
// and again once the panel closes or its live switch is off, a forward only
// adds to the totals, so the feed costs no extra GPU sync or copy.

const (
	envExpertEvents = "OLLAMA_INKLING_EXPERT_EVENTS"
	// expertEventsForwards is the number of decode forwards the ring holds.
	expertEventsForwards = 1024
	// eventDecodeTokens is the largest number of tokens per sequence of a
	// forward recorded as decode (single steps and MTP verify steps).
	eventDecodeTokens = 8
	// eventMaxExperts is the width of the expert masks.
	eventMaxExperts = 128
)

// expertEventsIdle is how long after the last read the recorder keeps
// recording decode visits; 0 records always (tests, and the env value
// "always").
var expertEventsIdle = 10 * time.Second

// expertEventsEnabled reads OLLAMA_INKLING_EXPERT_EVENTS: on unless 0,
// false or off; "always" also records while nobody reads the feed.
func expertEventsEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(envExpertEvents))) {
	case "0", "false", "off", "no":
		return false
	case "always":
		expertEventsIdle = 0
	}
	return true
}

// expertMask is a set of expert ids below eventMaxExperts.
type expertMask [eventMaxExperts / 64]uint64

func (m *expertMask) set(e int) { m[e>>6] |= 1 << (uint(e) & 63) }

func (m expertMask) has(e int) bool { return m[e>>6]&(1<<(uint(e)&63)) != 0 }

func (m expertMask) and(o expertMask) expertMask {
	for i := range m {
		m[i] &= o[i]
	}
	return m
}

func (m expertMask) andNot(o expertMask) expertMask {
	for i := range m {
		m[i] &^= o[i]
	}
	return m
}

func (m expertMask) count() int {
	n := 0
	for _, w := range m {
		n += bits.OnesCount64(w)
	}
	return n
}

// ids lists the set's experts in ascending order (never nil, so JSON has []).
func (m expertMask) ids() []int {
	out := make([]int, 0, m.count())
	for i, w := range m {
		for w != 0 {
			b := bits.TrailingZeros64(w)
			out = append(out, i*64+b)
			w &^= 1 << uint(b)
		}
	}
	return out
}

func maskOf[T int | int32](ids []T) expertMask {
	var m expertMask
	for _, e := range ids {
		m.set(int(e))
	}
	return m
}

// expertEvent is one decode MoE visit.
type expertEvent struct {
	forward     uint64
	visit       int
	layer, pass int
	rows        int
	ids         []int32   // row 0's top-k, heaviest first
	w           []float32 // row 0's normalized weights (sum 1)
	chosen      expertMask
	resident    expertMask // the layer's residency before the visit's reads
	predicted   expertMask // experts the prefetcher queued for this visit
	used        expertMask // experts the visit ran (resident or read)
	loaded      expertMask // experts read into slots by the visit
	prefetched  expertMask // loaded experts served by the staging pool
	routes      int
	misses      int // routes on non-resident experts (stats Misses)
	dropped     int // routes the threshold rule dropped
	loads       int
	readWait    time.Duration
}

type eventForward struct {
	forward uint64
	tokens  int
	visits  []expertEvent
}

// eventTotals are cumulative counters of one forward kind.
type eventTotals struct {
	forwards, tokens               uint64
	routes, misses, dropped, loads uint64
	readWait                       time.Duration
}

func (t eventTotals) api() api.InklingExpertTotals {
	return api.InklingExpertTotals{
		Forwards: t.forwards, Tokens: t.tokens, Routes: t.routes, Hits: t.routes - t.misses, Misses: t.misses,
		Dropped: t.dropped, Loads: t.loads, ReadWaitUS: t.readWait.Microseconds(),
	}
}

type expertEvents struct {
	c *expertCache

	// Model goroutine only.
	decode  bool // the running forward is a decode forward
	record  bool // ... and its visits are recorded (someone reads the feed)
	cur     eventForward
	open    *expertEvent // the running visit's record, nil outside decode visits
	pending eventTotals  // the running forward's counters

	watchedAt atomic.Int64 // unix nanoseconds of the last read

	mu       sync.Mutex
	ring     []eventForward
	head     int // next ring slot
	held     int
	evicted  uint64 // newest decode forward the ring dropped
	latest   uint64
	totals   [2]eventTotals // decode, prefill
	resident []expertMask
	stats    ExpertCacheStats
	statsAt  uint64
}

func newExpertEvents(c *expertCache) *expertEvents {
	if c.experts > eventMaxExperts {
		slog.Warn("Inkling2 expert events off: too many experts", "experts", c.experts, "max", eventMaxExperts)
		return nil
	}
	return &expertEvents{c: c, ring: make([]eventForward, expertEventsForwards)}
}

func (ev *expertEvents) beginForward(forward uint64, tokensPerSeq int) {
	if ev == nil {
		return
	}
	ev.decode = tokensPerSeq <= eventDecodeTokens
	ev.record = ev.decode && ev.watched()
	ev.cur = eventForward{forward: forward}
	ev.open, ev.pending = nil, eventTotals{}
}

// decoding reports whether the running forward records visits.
func (ev *expertEvents) decoding() bool { return ev != nil && ev.record }

// watched reports whether a reader asked for the feed recently enough to
// record (always when expertEventsIdle is 0).
func (ev *expertEvents) watched() bool {
	if expertEventsIdle <= 0 {
		return true
	}
	return time.Since(time.Unix(0, ev.watchedAt.Load())) < expertEventsIdle
}

// visit records a synced visit before its reads: ids and w are the true
// top-k of every row (w as the model computed them), keep marks the routes
// that run (nil: all), need the experts the visit uses and resident the
// layer's residency (expertSlot) now.
func (ev *expertEvents) visit(s *expertSlots, pass, rows int, ids []int32, w []float32, keep []bool, need []int32, misses, dropped int) {
	if ev == nil {
		return
	}
	ev.pending.routes += uint64(len(ids))
	ev.pending.misses += uint64(misses)
	ev.pending.dropped += uint64(dropped)
	if !ev.record {
		return
	}
	c := ev.c
	k := len(ids) / max(rows, 1)
	e := expertEvent{
		forward: ev.cur.forward, visit: c.visit, layer: s.layer, pass: pass, rows: rows,
		ids: append([]int32(nil), ids[:k]...), w: make([]float32, k),
		chosen: maskOf(ids), used: maskOf(need), routes: len(ids), misses: misses, dropped: dropped,
	}
	var sum float64
	if len(w) >= k {
		for j := range k {
			sum += float64(w[j])
		}
		for j := range k {
			e.w[j] = float32(float64(w[j]) / max(sum, 1e-30))
		}
	}
	// Heaviest first, as the route trace (stable: ties keep router order).
	order := make([]int, k)
	for j := range order {
		order[j] = j
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(e.w[b], e.w[a]) })
	ids0, w0 := slices.Clone(e.ids), slices.Clone(e.w)
	for j, o := range order {
		e.ids[j], e.w[j] = ids0[o], w0[o]
	}
	if keep == nil {
		e.used = e.chosen
	}
	for x, slot := range s.expertSlot {
		if slot >= 0 {
			e.resident.set(x)
		}
	}
	if t := c.pf.targets[c.visit]; t != nil && t.sets[recallQueued] != nil {
		for x, on := range t.sets[recallQueued] {
			if on {
				e.predicted.set(x)
			}
		}
	}
	ev.cur.visits = append(ev.cur.visits, e)
	ev.open = &ev.cur.visits[len(ev.cur.visits)-1]
}

// fullyResident records a visit of a layer that holds every expert: no
// reads, no misses. ids and w are evaluated only for decode forwards.
func (ev *expertEvents) fullyResident(s *expertSlots, pass, rows int, read func() ([]int32, []float32)) {
	if ev == nil {
		return
	}
	if !ev.record {
		ev.pending.routes += uint64(rows * ev.c.topK)
		return
	}
	ids, w := read()
	ev.visit(s, pass, rows, ids, w, nil, nil, 0, 0)
}

// loaded records the experts one load wrote into slots (a segmented visit
// loads more than once) and how long their bytes took.
func (ev *expertEvents) loaded(missing []int, fetched []fetchedExpert, wait time.Duration) {
	if ev == nil {
		return
	}
	ev.pending.loads += uint64(len(missing))
	ev.pending.readWait += wait
	e := ev.open
	if e == nil {
		return
	}
	for i, x := range missing {
		e.loaded.set(x)
		if fetched[i].staged != nil || fetched[i].prefetched {
			e.prefetched.set(x)
		}
	}
	e.loads += len(missing)
	e.readWait += wait
}

// closeVisit ends the running visit's record.
func (ev *expertEvents) closeVisit() {
	if ev != nil {
		ev.open = nil
	}
}

// endForward commits the forward: its records (decode), the totals, the
// residency of every layer and a copy of the cache counters, so a reader
// sees records and counters of the same forward.
func (ev *expertEvents) endForward(tokens int) {
	if ev == nil {
		return
	}
	c := ev.c
	ev.open = nil
	ev.cur.tokens = tokens
	resident := make([]expertMask, len(c.layers))
	for l, s := range c.layers {
		for x, slot := range s.expertSlot {
			if slot >= 0 {
				resident[l].set(x)
			}
		}
	}
	var stats ExpertCacheStats
	if c.store != nil { // nil in the ring's unit test
		stats = c.Stats()
	}
	kind := 1
	if ev.decode {
		kind = 0
	}
	ev.mu.Lock()
	defer ev.mu.Unlock()
	t := &ev.totals[kind]
	t.forwards++
	t.tokens += uint64(tokens)
	t.routes += ev.pending.routes
	t.misses += ev.pending.misses
	t.dropped += ev.pending.dropped
	t.loads += ev.pending.loads
	t.readWait += ev.pending.readWait
	if ev.record {
		if ev.held == len(ev.ring) {
			ev.evicted = ev.ring[ev.head].forward
		}
		ev.ring[ev.head] = ev.cur
		ev.head = (ev.head + 1) % len(ev.ring)
		ev.held = min(ev.held+1, len(ev.ring))
	}
	ev.latest = ev.cur.forward
	ev.resident = resident
	ev.stats, ev.statsAt = stats, ev.cur.forward
	ev.cur = eventForward{}
}

// reset empties the ring and the totals (setPolicy clears the counters).
func (ev *expertEvents) reset() {
	if ev == nil {
		return
	}
	ev.mu.Lock()
	defer ev.mu.Unlock()
	clear(ev.ring)
	ev.head, ev.held, ev.evicted = 0, 0, 0
	ev.totals = [2]eventTotals{}
	ev.stats = ExpertCacheStats{}
}

// Default and largest number of forwards one snapshot returns.
const (
	defaultEventsLimit = 64
	maxEventsLimit     = expertEventsForwards
)

// snapshot returns the decode forwards after since (at most limit, the most
// recent) and the state at the latest forward. withResident adds every
// record's resident_ids.
func (ev *expertEvents) snapshot(since uint64, limit int, withResident bool) api.InklingExpertsResponse {
	ev.watchedAt.Store(time.Now().UnixNano())
	c := ev.c
	if limit <= 0 {
		limit = defaultEventsLimit
	}
	limit = min(limit, maxEventsLimit)
	resp := api.InklingExpertsResponse{
		Available: true, Layers: len(c.layers), Experts: c.experts, TopK: c.topK, Passes: c.passes,
		Mode: c.cfg.Mode.String(), Prefetch: c.pf.cfg.String(), Capacity: len(ev.ring), Since: since,
		Records: []api.InklingExpertRecord{},
	}
	if c.cfg.Mode == expertModeThreshold {
		resp.Threshold = c.cfg.Threshold.String()
	}
	if c.model != nil {
		for _, v := range c.model.plan {
			resp.Plan = append(resp.Plan, api.InklingExpertVisit{Layer: v.layer, Pass: v.pass})
		}
	}
	for _, s := range c.layers {
		resp.Slots = append(resp.Slots, s.slots)
	}

	ev.mu.Lock()
	var forwards []eventForward
	for i := range ev.held {
		f := ev.ring[(ev.head-ev.held+i+len(ev.ring))%len(ev.ring)]
		if i == 0 {
			resp.Oldest = f.forward
		}
		if f.forward > since {
			forwards = append(forwards, f)
		}
	}
	resp.Forward = ev.latest
	resp.Decode, resp.Prefill = ev.totals[0].api(), ev.totals[1].api()
	resident := ev.resident
	stats, statsAt := ev.stats, ev.statsAt
	evicted := ev.evicted
	ev.mu.Unlock()

	resp.PrefillTokens = resp.Prefill.Tokens
	resp.Truncated = len(forwards) > limit || evicted > since
	if len(forwards) > limit {
		forwards = forwards[len(forwards)-limit:]
	}
	for _, f := range forwards {
		for i := range f.visits {
			resp.Records = append(resp.Records, f.visits[i].api(f.tokens, withResident))
		}
	}
	for _, m := range resident {
		resp.Resident = append(resp.Resident, m.ids())
		resp.ResidentCount = append(resp.ResidentCount, m.count())
	}
	if statsAt != 0 || stats.Forwards != 0 {
		resp.Stats = statsAPI(stats, statsAt)
	}
	return resp
}

func (e *expertEvent) api(tokens int, withResident bool) api.InklingExpertRecord {
	ids := make([]int, len(e.ids))
	for i, x := range e.ids {
		ids[i] = int(x)
	}
	r := api.InklingExpertRecord{
		Forward: e.forward, Tokens: tokens, Visit: e.visit, Layer: e.layer, Pass: e.pass, Rows: e.rows,
		IDs: ids, W: e.w,
		ChosenIDs:     e.chosen.ids(),
		HitIDs:        e.chosen.and(e.resident).ids(),
		LoadedIDs:     e.loaded.ids(),
		PrefetchedIDs: e.prefetched.ids(),
		WaitedIDs:     e.loaded.andNot(e.prefetched).ids(),
		SkippedIDs:    e.chosen.andNot(e.used).ids(),
		PredictedIDs:  e.predicted.ids(),
		WastedIDs:     e.predicted.andNot(e.used).ids(),
		Routes:        e.routes, Hits: e.routes - e.misses, Misses: e.misses, Dropped: e.dropped, Loads: e.loads,
		ReadWaitUS: e.readWait.Microseconds(),
	}
	if withResident {
		r.ResidentIDs = e.resident.ids()
	}
	return r
}

func statsAPI(s ExpertCacheStats, at uint64) *api.InklingExpertStats {
	p := s.PrefetchStats
	return &api.InklingExpertStats{
		AtForward: at, Mode: s.Mode, Tokens: s.Tokens, Forwards: s.Forwards,
		Routes: s.Routes, Hits: s.Hits, Misses: s.Misses, HitRate: s.HitRate(),
		Loads: s.Loads, Dropped: s.Dropped, DroppedMass: s.DroppedMass, TokenVisits: s.TokenVisits,
		Reads: s.Reads, BytesRead: s.BytesRead, ReadWaitUS: s.ReadWait.Microseconds(),
		Slots: s.Slots, SlotBytes: s.SlotBytes,
		PrefetchReads: p.Reads, PrefetchServed: p.StagedHits + p.InflightHit + p.Takeovers,
		PrefetchWasted: p.Wasted, PrefetchCancelled: p.Cancelled,
	}
}

// ExpertEvents returns the expert event feed after forward since (at most
// limit decode forwards; 0 for the default) and false when the model has no
// SSD expert cache or the feed is off.
func (m *targetModel) ExpertEvents(since uint64, limit int, withResident bool) (api.InklingExpertsResponse, bool) {
	if m.experts == nil || m.experts.events == nil {
		return api.InklingExpertsResponse{}, false
	}
	return m.experts.events.snapshot(since, limit, withResident), true
}
