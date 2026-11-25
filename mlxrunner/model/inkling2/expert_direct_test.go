package inkling2

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// Writing experts straight into slot memory gives the same logits and the
// same routing counters as the MLX slice updates, with and without prefetch
// (staged experts are copied, on-demand reads land in the slot), in exact and
// threshold modes, and the direct path is the one that ran.
func TestDirectSlotsBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 43)
			ref := loadTiny(t, c, f.quantized)
			var want []float32
			for _, p := range prefetchPrompts(c) {
				want = append(want, runPrompt(t, ref, p.ids, p.prefill)...)
			}
			for _, mode := range []struct {
				name string
				cfg  expertCacheConfig
			}{
				{"exact", f.config(expertModeExact, 3)},
				{"exact 2 slots", f.config(expertModeExact, 2)},
				{"threshold weight:0.45", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})},
			} {
				for _, pf := range []string{"off", "router", "both:4:2"} {
					run := func(direct bool) (prefetchRun, int) {
						cfg := withPrefetch(t, mode.cfg, pf)
						cfg.DirectSlots = direct
						var m *targetModel
						r := runPrefetch(t, f, cfg, func(cached *targetModel) { m = cached })
						return r, m.experts.directLoads
					}
					name := mode.name + " prefetch " + pf
					on, directOn := run(true)
					off, directOff := run(false)
					if !slices.Equal(on.logits, off.logits) {
						t.Fatalf("%s: direct slot logits differ (max |diff| %g)", name, maxAbsDiff(on.logits, off.logits))
					}
					if mode.cfg.Mode == expertModeExact && !slices.Equal(on.logits, want) {
						t.Fatalf("%s: direct slots differ from the resident model", name)
					}
					a, b := on.stats, off.stats
					if a.Loads != b.Loads || a.Misses != b.Misses || a.Hits != b.Hits || a.Dropped != b.Dropped {
						t.Fatalf("%s: routing counters differ: %+v vs %+v", name, a, b)
					}
					if directOn == 0 || directOff != 0 {
						t.Fatalf("%s: direct loads %d (on) and %d (off)", name, directOn, directOff)
					}
					t.Logf("%s: %d loads, %d direct, staged hits %d", name, a.Loads, directOn, a.PrefetchStats.StagedHits)
				}
			}
		})
	})
}

// Per-visit taus: a list equal to the global tau changes nothing; raising
// the tau of some visits reads fewer experts.
func TestVisitTausOnTinyModel(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 47)
			base := thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.3})
			plain := runPrefetch(t, f, withPrefetch(t, base, "off"), nil)
			same := base
			same.Threshold.Visits, _ = parseVisitTaus("v0-9=0.3")
			if got := runPrefetch(t, f, withPrefetch(t, same, "off"), nil); !slices.Equal(got.logits, plain.logits) || got.stats.Loads != plain.stats.Loads {
				t.Fatal("uniform per-visit taus differ from the global tau")
			}
			high := base
			high.Threshold.Visits, _ = parseVisitTaus("v0-4=0.9")
			got := runPrefetch(t, f, withPrefetch(t, high, "off"), nil)
			if got.stats.Loads >= plain.stats.Loads || got.stats.Dropped <= plain.stats.Dropped {
				t.Fatalf("raised taus: loads %d dropped %d vs %d and %d", got.stats.Loads, got.stats.Dropped, plain.stats.Loads, plain.stats.Dropped)
			}
		})
	})
}
