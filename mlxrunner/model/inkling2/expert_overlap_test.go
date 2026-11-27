package inkling2

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// Overlapped visits (resident routes queued before the reads finish) give the
// same logits and routing counters as one gather after the reads, with and
// without prefetch, at several taus and slot counts, and the overlapped path
// is the one that ran.
func TestOverlapBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 53)
			for _, mode := range []struct {
				name string
				cfg  expertCacheConfig
			}{
				{"threshold weight:0.45", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})},
				{"threshold weight:0.2", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.2})},
				{"threshold weight:0.01 2 slots", thresholdConfig(f, 2, thresholdPolicy{Rule: thresholdWeight, Tau: 0.01})},
			} {
				for _, pf := range []string{"off", "router", "both:4:2"} {
					run := func(overlap bool) (prefetchRun, int) {
						cfg := withPrefetch(t, mode.cfg, pf)
						cfg.DirectSlots = true
						cfg.Overlap = overlap
						var m *targetModel
						r := runPrefetch(t, f, cfg, func(cached *targetModel) { m = cached })
						return r, m.experts.overlapVisits
					}
					name := mode.name + " prefetch " + pf
					on, visitsOn := run(true)
					off, visitsOff := run(false)
					if !slices.Equal(on.logits, off.logits) {
						t.Fatalf("%s: overlapped logits differ (max |diff| %g)", name, maxAbsDiff(on.logits, off.logits))
					}
					a, b := on.stats, off.stats
					if a.Loads != b.Loads || a.Misses != b.Misses || a.Hits != b.Hits || a.Dropped != b.Dropped {
						t.Fatalf("%s: routing counters differ: %+v vs %+v", name, a, b)
					}
					if visitsOn == 0 || visitsOff != 0 {
						t.Fatalf("%s: overlapped visits %d (on) and %d (off)", name, visitsOn, visitsOff)
					}
					t.Logf("%s: %d loads, %d overlapped visits", name, a.Loads, visitsOn)
				}
			}
		})
	})
}

// Chunked on-demand reads (one expert split across all readers) write the
// same bytes: same logits and counters as whole-expert reads, with and
// without direct slots and prefetch.
func TestChunkedReadsBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 59)
			base := thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.2})
			for _, direct := range []bool{true, false} {
				for _, pf := range []string{"off", "router"} {
					run := func(kb int) prefetchRun {
						cfg := withPrefetch(t, base, pf)
						cfg.DirectSlots, cfg.Overlap, cfg.ReadChunkKB = direct, direct, kb
						var m *targetModel
						r := runPrefetch(t, f, cfg, func(cached *targetModel) { m = cached })
						if kb > 0 && len(m.experts.store.chunks(0)) < 2 {
							t.Fatalf("chunk %d KB does not split a tiny expert", kb)
						}
						return r
					}
					whole, chunked := run(0), run(1)
					if !slices.Equal(whole.logits, chunked.logits) {
						t.Fatalf("direct %v prefetch %s: chunked logits differ (max |diff| %g)", direct, pf, maxAbsDiff(whole.logits, chunked.logits))
					}
					a, b := whole.stats, chunked.stats
					if a.Loads != b.Loads || a.Misses != b.Misses || a.BytesRead != b.BytesRead || a.Reads != b.Reads {
						t.Fatalf("direct %v prefetch %s: counters differ: %+v vs %+v", direct, pf, a, b)
					}
				}
			}
		})
	})
}
