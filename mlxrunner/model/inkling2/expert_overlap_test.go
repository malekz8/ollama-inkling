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
