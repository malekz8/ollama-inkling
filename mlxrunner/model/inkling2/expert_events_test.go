package inkling2

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestExpertMask(t *testing.T) {
	var m expertMask
	for _, e := range []int{0, 5, 63, 64, 100, 127} {
		m.set(e)
	}
	if got := m.ids(); !slices.Equal(got, []int{0, 5, 63, 64, 100, 127}) {
		t.Fatalf("ids %v", got)
	}
	if m.count() != 6 || !m.has(64) || m.has(65) {
		t.Fatalf("count %d has(64) %v has(65) %v", m.count(), m.has(64), m.has(65))
	}
	o := maskOf([]int32{5, 64, 99})
	if got := m.and(o).ids(); !slices.Equal(got, []int{5, 64}) {
		t.Fatalf("and %v", got)
	}
	if got := m.andNot(o).ids(); !slices.Equal(got, []int{0, 63, 100, 127}) {
		t.Fatalf("andNot %v", got)
	}
	if got := (expertMask{}).ids(); got == nil || len(got) != 0 {
		t.Fatalf("empty ids %#v, want []", got)
	}
}

// The ring keeps the last expertEventsForwards decode forwards, returns
// those after since (the most recent limit of them), counts prefill forwards
// only in their totals and reports when forwards after since are gone.
// alwaysRecord turns the idle pause off for a test.
func alwaysRecord(t testing.TB) {
	old := expertEventsIdle
	expertEventsIdle = 0
	t.Cleanup(func() { expertEventsIdle = old })
}

func TestExpertEventsRing(t *testing.T) {
	alwaysRecord(t)
	c := &expertCache{experts: 128, topK: 2, passes: 1}
	c.pf = newPrefetcher(c, defaultPrefetchConfig())
	ev := newExpertEvents(c)
	s := &expertSlots{cache: c, layer: 3, expertSlot: make([]int, 128)}
	for i := range s.expertSlot {
		s.expertSlot[i] = -1
	}
	s.expertSlot[7], s.expertSlot[9] = 0, 1
	c.layers = []*expertSlots{s}

	forward := uint64(0)
	step := func(tokensPerSeq int, staged bool) {
		forward++
		ev.beginForward(forward, tokensPerSeq)
		c.visit = 0
		// Prediction for visit 0: experts 11 (used) and 12 (wasted).
		c.pf.targets[0] = &prefetchTarget{}
		c.pf.targets[0].sets[recallQueued] = make([]bool, 128)
		c.pf.targets[0].sets[recallQueued][11] = true
		c.pf.targets[0].sets[recallQueued][12] = true
		// Row 0 routes 7 (resident) and 11 (missing, read); row 1 routes 9
		// and 13 (missing, dropped).
		ids, w := []int32{7, 11, 9, 13}, []float32{3, 1, 0.6, 0.4}
		keep := []bool{true, true, true, false}
		ev.visit(s, 0, 2, ids, w, keep, []int32{7, 9, 11}, 2, 1)
		fetched := []fetchedExpert{{}}
		if staged {
			fetched[0].staged = &stagedEntry{}
		}
		ev.loaded([]int{11}, fetched, 250*time.Microsecond)
		ev.closeVisit()
		ev.loaded([]int{50}, []fetchedExpert{{}}, time.Millisecond) // outside a visit: totals only
		ev.endForward(2 * tokensPerSeq)
		delete(c.pf.targets, 0)
	}
	step(512, false) // prefill
	step(1, true)
	got := ev.snapshot(0, 0, true)
	if got.Forward != 2 || len(got.Records) != 1 || got.Prefill.Forwards != 1 || got.Decode.Forwards != 1 || got.PrefillTokens != 1024 {
		t.Fatalf("snapshot %+v", got)
	}
	r := got.Records[0]
	want := api.InklingExpertRecord{
		Forward: 2, Tokens: 2, Visit: 0, Layer: 3, Pass: 0, Rows: 2,
		IDs: []int{7, 11}, W: []float32{0.75, 0.25},
		ChosenIDs: []int{7, 9, 11, 13}, ResidentIDs: []int{7, 9}, HitIDs: []int{7, 9},
		LoadedIDs: []int{11}, PrefetchedIDs: []int{11}, WaitedIDs: []int{},
		SkippedIDs: []int{13}, PredictedIDs: []int{11, 12}, WastedIDs: []int{12},
		Routes: 4, Hits: 2, Misses: 2, Dropped: 1, Loads: 1, ReadWaitUS: 250,
	}
	gj, _ := json.Marshal(r)
	wj, _ := json.Marshal(want)
	if string(gj) != string(wj) {
		t.Fatalf("record\n got %s\nwant %s", gj, wj)
	}
	if d := got.Decode; d.Routes != 4 || d.Misses != 2 || d.Hits != 2 || d.Dropped != 1 || d.Loads != 2 || d.ReadWaitUS != 1250 {
		t.Fatalf("decode totals %+v", d)
	}
	if !slices.Equal(got.Resident[0], []int{7, 9}) || got.ResidentCount[0] != 2 {
		t.Fatalf("resident %v %v", got.Resident, got.ResidentCount)
	}
	if got := ev.snapshot(0, 0, false).Records[0].ResidentIDs; got != nil {
		t.Fatalf("resident=0 still lists resident ids %v", got)
	}

	// Fill the ring past its capacity.
	for range expertEventsForwards + 10 {
		step(1, false)
	}
	all := ev.snapshot(0, expertEventsForwards, false)
	if len(all.Records) != expertEventsForwards || !all.Truncated || all.Oldest != forward-expertEventsForwards+1 {
		t.Fatalf("after wrap: %d records, truncated %v, oldest %d (latest %d)", len(all.Records), all.Truncated, all.Oldest, all.Forward)
	}
	recent := ev.snapshot(forward-3, 0, false)
	if len(recent.Records) != 3 || recent.Truncated || recent.Records[0].Forward != forward-2 {
		t.Fatalf("since %d: %d records from %d, truncated %v", forward-3, len(recent.Records), recent.Records[0].Forward, recent.Truncated)
	}
	limited := ev.snapshot(forward-10, 4, false)
	if len(limited.Records) != 4 || !limited.Truncated || limited.Records[3].Forward != forward {
		t.Fatalf("limit 4: %d records, truncated %v", len(limited.Records), limited.Truncated)
	}
	if n := len(ev.snapshot(forward, 0, false).Records); n != 0 {
		t.Fatalf("since latest: %d records", n)
	}
}

// The feed changes nothing: logits and cache counters are bit identical with
// events on and off (exact and threshold, with prefetch, decode steps,
// grouped and short prefills, partly and fully resident layers). Its records
// add up to the cache counters, and their expert sets are consistent.
// Nobody reading: decode visits are not recorded (no copies, no extra sync),
// but the decode and prefill totals still add up. A read starts recording
// from the next forward; idle again, it stops.
func TestExpertEventsPauseWhenUnwatched(t *testing.T) {
	old := expertEventsIdle
	expertEventsIdle = 50 * time.Millisecond
	t.Cleanup(func() { expertEventsIdle = old })
	c := &expertCache{experts: 128, topK: 2, passes: 1}
	c.pf = newPrefetcher(c, defaultPrefetchConfig())
	ev := newExpertEvents(c)
	s := &expertSlots{cache: c, layer: 0, expertSlot: make([]int, 128)}
	for i := range s.expertSlot {
		s.expertSlot[i] = -1
	}
	c.layers = []*expertSlots{s}
	forward := uint64(0)
	step := func() bool {
		forward++
		ev.beginForward(forward, 1)
		rec := ev.decoding()
		ev.visit(s, 0, 1, []int32{3, 4}, []float32{0.5, 0.5}, nil, []int32{3, 4}, 2, 0)
		ev.closeVisit()
		ev.endForward(1)
		return rec
	}
	if step() || step() {
		t.Fatal("recorded with no reader")
	}
	first := ev.snapshot(0, 0, false)
	if len(first.Records) != 0 || first.Decode.Forwards != 2 || first.Decode.Routes != 4 || first.Decode.Misses != 4 {
		t.Fatalf("unwatched: %d records, decode %+v", len(first.Records), first.Decode)
	}
	if !step() {
		t.Fatal("not recording right after a read")
	}
	if got := ev.snapshot(first.Forward, 0, false); len(got.Records) != 1 || got.Records[0].Forward != 3 {
		t.Fatalf("watched: %+v", got.Records)
	}
	time.Sleep(80 * time.Millisecond)
	if step() {
		t.Fatal("still recording after the idle time")
	}
	if got := ev.snapshot(0, 0, false); got.Decode.Forwards != 4 || len(got.Records) != 1 {
		t.Fatalf("after idle: decode %+v, %d records", got.Decode, len(got.Records))
	}
}

func TestExpertEventsBitIdentical(t *testing.T) {
	alwaysRecord(t)
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 43)
			for _, mode := range []struct {
				name string
				cfg  expertCacheConfig
			}{
				{"exact", withPrefetch(t, f.config(expertModeExact, 3), "both")},
				{"threshold weight:0.45", withPrefetch(t, thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45}), "both")},
				{"threshold fully resident", thresholdConfig(f, c.Experts, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})},
			} {
				off := mode.cfg
				off.Events = false
				a := runPrefetch(t, f, off, nil)
				var m *targetModel
				b := runPrefetch(t, f, mode.cfg, func(cached *targetModel) { m = cached })
				if !slices.Equal(a.logits, b.logits) {
					t.Fatalf("%s: logits differ with events on (max |diff| %g)", mode.name, maxAbsDiff(a.logits, b.logits))
				}
				sa, sb := a.stats, b.stats
				if sa.Routes != sb.Routes || sa.Misses != sb.Misses || sa.Loads != sb.Loads || sa.Dropped != sb.Dropped || sa.DroppedMass != sb.DroppedMass {
					t.Fatalf("%s: counters differ: off %+v on %+v", mode.name, sa, sb)
				}
				feed, ok := m.ExpertEvents(0, expertEventsForwards, true)
				if !ok {
					t.Fatalf("%s: no feed", mode.name)
				}
				checkFeed(t, mode.name, m, feed, sb)
				// INKLING_EXPERT_EVENTS_DUMP=<path> writes the last decode forward
				// of the threshold run as an example response.
				if path := os.Getenv("INKLING_EXPERT_EVENTS_DUMP"); path != "" && mode.name == "threshold weight:0.45" {
					last, _ := m.ExpertEvents(feed.Forward-1, 1, true)
					data, _ := json.MarshalIndent(last, "", "  ")
					if err := os.WriteFile(path, data, 0o644); err != nil {
						t.Fatal(err)
					}
				}
			}
		})
	})
}

func checkFeed(t *mlxtest.T, name string, m *targetModel, feed api.InklingExpertsResponse, s ExpertCacheStats) {
	t.Helper()
	st := feed.Stats
	if st == nil || st.Routes != s.Routes || st.Misses != s.Misses || st.Loads != s.Loads || st.Dropped != s.Dropped || st.AtForward != feed.Forward {
		t.Fatalf("%s: feed stats %+v, cache %+v", name, st, s)
	}
	d, p := feed.Decode, feed.Prefill
	if d.Routes+p.Routes != s.Routes || d.Misses+p.Misses != s.Misses || d.Loads+p.Loads != s.Loads || d.Dropped+p.Dropped != s.Dropped {
		t.Fatalf("%s: decode %+v + prefill %+v != cache %+v", name, d, p, s)
	}
	if d.Tokens+p.Tokens != s.Tokens || d.Forwards+p.Forwards != s.Forwards || feed.Truncated {
		t.Fatalf("%s: tokens/forwards %+v %+v vs %d/%d, truncated %v", name, d, p, s.Tokens, s.Forwards, feed.Truncated)
	}
	var sum api.InklingExpertTotals
	perForward := map[uint64]int{}
	var prefetched, skipped, wasted, loaded int
	for _, r := range feed.Records {
		perForward[r.Forward]++
		sum.Routes += uint64(r.Routes)
		sum.Misses += uint64(r.Misses)
		sum.Loads += uint64(r.Loads)
		sum.Dropped += uint64(r.Dropped)
		chosen, resident := maskOf(r.ChosenIDs), maskOf(r.ResidentIDs)
		hit, ld, pf, sk := maskOf(r.HitIDs), maskOf(r.LoadedIDs), maskOf(r.PrefetchedIDs), maskOf(r.SkippedIDs)
		if hit != chosen.and(resident) || ld.and(resident) != (expertMask{}) || pf.andNot(ld) != (expertMask{}) ||
			maskOf(r.WaitedIDs) != ld.andNot(pf) || sk.and(resident) != (expertMask{}) || sk.and(ld) != (expertMask{}) {
			t.Fatalf("%s: inconsistent sets %+v", name, r)
		}
		// Every chosen expert is a hit, loaded or skipped.
		if hit.count()+ld.count()+sk.count() != chosen.count() || len(r.IDs) != m.config.TopK || r.Loads != ld.count() {
			t.Fatalf("%s: chosen %v != hit %v + loaded %v + skipped %v", name, r.ChosenIDs, r.HitIDs, r.LoadedIDs, r.SkippedIDs)
		}
		if r.Rows == 1 && r.Misses != chosen.andNot(resident).count() {
			t.Fatalf("%s: misses %d for chosen %v resident %v", name, r.Misses, r.ChosenIDs, r.ResidentIDs)
		}
		var ws float32
		for _, w := range r.W {
			ws += w
		}
		if ws < 0.999 || ws > 1.001 || !slices.Contains(r.ChosenIDs, r.IDs[0]) || r.W[0] < r.W[len(r.W)-1] {
			t.Fatalf("%s: weights %v ids %v", name, r.W, r.IDs)
		}
		prefetched += pf.count()
		skipped += sk.count()
		wasted += len(r.WastedIDs)
		loaded += ld.count()
	}
	if sum.Routes != d.Routes || sum.Misses != d.Misses || sum.Loads != d.Loads || sum.Dropped != d.Dropped {
		t.Fatalf("%s: records sum %+v != decode totals %+v", name, sum, d)
	}
	if uint64(len(perForward)) != d.Forwards {
		t.Fatalf("%s: records cover %d forwards, decode forwards %d", name, len(perForward), d.Forwards)
	}
	for f, n := range perForward {
		if n != len(m.plan) {
			t.Fatalf("%s: forward %d has %d records, plan has %d visits", name, f, n, len(m.plan))
		}
	}
	full := feed.Slots[0] == m.config.Experts
	t.Logf("%s: %d decode forwards, %d records, loaded %d (prefetched %d), skipped %d, wasted %d; prefill %d tokens",
		name, d.Forwards, len(feed.Records), loaded, prefetched, skipped, wasted, feed.PrefillTokens)
	switch {
	case full:
		if loaded != 0 || d.Misses != 0 {
			t.Fatalf("%s: fully resident but loaded %d misses %d", name, loaded, d.Misses)
		}
	case feed.Prefetch != "off" && (prefetched == 0 || wasted == 0):
		t.Fatalf("%s: no prefetched (%d) or wasted (%d) experts recorded", name, prefetched, wasted)
	}
	if feed.Mode == "threshold" && !full && skipped == 0 {
		t.Fatalf("%s: threshold mode skipped nothing", name)
	}
}

// benchToken builds an Inkling-shaped cache (24 layers, 48 visits, 128
// experts, top-8, 45 resident per layer, 6 predictions per visit) and returns
// one decode token's worth of recorder calls.
func benchToken(b *testing.B) (*expertEvents, func(forward uint64)) {
	c := &expertCache{experts: 128, topK: 8, passes: 3}
	c.pf = newPrefetcher(c, defaultPrefetchConfig())
	ev := newExpertEvents(c)
	var plan []int // layer of each visit: 6, then 12 looped 3x, then 6
	for l := range 6 {
		plan = append(plan, l)
	}
	for range 3 {
		for l := 6; l < 18; l++ {
			plan = append(plan, l)
		}
	}
	for l := 18; l < 24; l++ {
		plan = append(plan, l)
	}
	for l := range 24 {
		s := &expertSlots{cache: c, layer: l, expertSlot: make([]int, 128)}
		for i := range s.expertSlot {
			s.expertSlot[i] = -1
			if (i*7+l)%128 < 45 {
				s.expertSlot[i] = i
			}
		}
		c.layers = append(c.layers, s)
	}
	for v := range plan {
		t := &prefetchTarget{}
		t.sets[recallQueued] = make([]bool, 128)
		for k := range 6 {
			t.sets[recallQueued][(v*11+k*17)%128] = true
		}
		c.pf.targets[v] = t
	}
	ids := make([]int32, 8)
	w := []float32{0.3, 0.2, 0.15, 0.1, 0.1, 0.07, 0.05, 0.03}
	keep := []bool{true, true, true, true, true, true, true, false}
	fetched := []fetchedExpert{{staged: &stagedEntry{}}, {}, {}}
	return ev, func(forward uint64) {
		ev.beginForward(forward, 1)
		for v, l := range plan {
			c.visit = v
			for k := range ids {
				ids[k] = int32((int(forward)*13 + v*5 + k*29) % 128)
			}
			need := slices.Compact(sortedCopy(ids[:7]))
			ev.visit(c.layers[l], v/24, 1, ids, w, keep, need, 3, 1)
			ev.loaded([]int{int(ids[0]), int(ids[1]), int(ids[2])}, fetched, 2*time.Millisecond)
			ev.closeVisit()
		}
		ev.endForward(1)
	}
}

// BenchmarkExpertEventsToken: the recorder's CPU time per decode token, while
// watched (records built and committed) and unwatched (totals only).
func BenchmarkExpertEventsToken(b *testing.B) {
	for _, watched := range []bool{false, true} {
		name := map[bool]string{false: "unwatched", true: "watched"}[watched]
		b.Run(name, func(b *testing.B) {
			old := expertEventsIdle
			expertEventsIdle = time.Hour // never read: paused
			if watched {
				expertEventsIdle = 0
			}
			defer func() { expertEventsIdle = old }()
			_, token := benchToken(b)
			b.ReportAllocs()
			b.ResetTimer()
			for i := range b.N {
				token(uint64(i + 1))
			}
		})
	}
}

// BenchmarkExpertEventsPoll: one studio poll (the last 2 decode forwards,
// resident=0) built and encoded, as the runner serves it.
func BenchmarkExpertEventsPoll(b *testing.B) {
	old := expertEventsIdle
	expertEventsIdle = 0
	defer func() { expertEventsIdle = old }()
	ev, token := benchToken(b)
	for f := range uint64(300) {
		token(f + 1)
	}
	b.ReportAllocs()
	b.ResetTimer()
	var size int
	for range b.N {
		data, _ := json.Marshal(ev.snapshot(298, 64, false))
		size = len(data)
	}
	b.ReportMetric(float64(size), "bytes/poll")
}
