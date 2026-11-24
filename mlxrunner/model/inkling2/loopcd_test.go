package inkling2

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// inklingShape is the real checkpoint's plan shape: 24 layers, residual
// blocks of 6, core layers [6, 18) looped 3 times.
func inklingShape() textConfig {
	return textConfig{
		NumLayers: 24, ResidualBlockSize: 6, NormalizeResidualValues: true,
		Loop: &loopConfig{Start: 6, End: 18, Passes: 3, GateRank: 64},
	}
}

func TestLoopPassesPlan(t *testing.T) {
	c := inklingShape()
	trained, err := c.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	short, err := c.withPasses(2)
	if err != nil {
		t.Fatal(err)
	}
	if c.Loop.Passes != 3 {
		t.Fatal("withPasses changed the caller's loop config")
	}
	plan, err := short.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	if len(trained) != 48 || len(plan) != 36 {
		t.Fatalf("visits: trained %d, 2 passes %d; want 48 and 36", len(trained), len(plan))
	}
	for i, v := range plan {
		want := trained[i]
		if i >= 30 { // the coda follows pass 1 instead of pass 2
			want = trained[i+12]
		}
		if v != want {
			t.Fatalf("visit %d: %+v, want %+v", i, v, want)
		}
	}
	// The drafter's taps: layer 5, layer 11 of pass 1, layer 17 of pass 2,
	// output. Pass 2 no longer runs, so layer 17 comes from pass 1.
	taps, err := remapTaps([]int{5, 23, 41, 48}, trained, plan)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(taps, []int{5, 23, 29, 36}) {
		t.Fatalf("taps %v, want [5 23 29 36]", taps)
	}
	same, err := remapTaps([]int{5, 23, 41, 48}, trained, trained)
	if err != nil || !slices.Equal(same, []int{5, 23, 41, 48}) {
		t.Fatalf("taps on the trained plan: %v, %v", same, err)
	}
	for _, n := range []int{1, 4} {
		if _, err := c.withPasses(n); err == nil {
			t.Fatalf("withPasses(%d) accepted", n)
		}
	}
	if same, err := c.withPasses(0); err != nil || same.Loop.Passes != 3 {
		t.Fatal("withPasses(0) changed the loop")
	}
}

func TestLoopSettingsFromEnv(t *testing.T) {
	t.Setenv(envLoopPasses, "2")
	t.Setenv(envLoopCD, "0.25")
	s, err := loopSettingsFromEnv()
	if err != nil || s.passes != 2 || s.omega != 0.25 {
		t.Fatalf("settings %+v, %v", s, err)
	}
	for _, bad := range []string{"-0.1", "x", "NaN", "9"} {
		t.Setenv(envLoopCD, bad)
		if _, err := loopSettingsFromEnv(); err == nil {
			t.Fatalf("%s=%s accepted", envLoopCD, bad)
		}
	}
}

// contrastPasses leaves the shared prelude blocks as they are and moves the
// rest to final + omega (final - first).
func TestContrastPasses(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			shared := mlx.FromValues([]float32{1, 2}, 1, 2).AsType(mlx.DTypeBFloat16)
			first := residualStream{
				blocks:  []*mlx.Array{shared, mlx.FromValues([]float32{1, 1}, 1, 2).AsType(mlx.DTypeBFloat16)},
				partial: mlx.FromValues([]float32{0, 4}, 1, 2),
			}
			final := residualStream{
				blocks:  []*mlx.Array{shared, mlx.FromValues([]float32{3, -1}, 1, 2).AsType(mlx.DTypeBFloat16)},
				partial: mlx.FromValues([]float32{2, 2}, 1, 2),
			}
			out := contrastPasses(final, first, 1, 0.5)
			if out.blocks[0] != shared {
				t.Fatal("shared prelude block was rewritten")
			}
			if final.blocks[1] == out.blocks[1] {
				t.Fatal("contrast wrote into the final stream")
			}
			if out.blocks[1].DType() != mlx.DTypeBFloat16 || out.partial.DType() != mlx.DTypeFloat32 {
				t.Fatal("contrast changed a dtype")
			}
			got := append(out.blocks[1].AsType(mlx.DTypeFloat32).Floats(), out.partial.Floats()...)
			want := []float32{4, -2, 3, 1} // 3+0.5*2, -1+0.5*(-2), 2+0.5*2, 2+0.5*(-2)
			if !slices.Equal(got, want) {
				t.Fatalf("contrast %v, want %v", got, want)
			}
		})
	})
}

// On the tiny looped model: omega 0 is today's decoding bit for bit, a
// positive omega moves the logits, and 2 passes run with their own caches.
func TestLoopCDOnTinyModel(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyKVConfig()
			tensors, _ := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, 5, 0.08)), tinyOQSpecs(c))
			m := loadTiny(t, c, tensors)
			ids := tinyKVStream(40)
			run := func(m *targetModel) []float32 {
				caches := newKVCaches(t, m, nil)
				defer freeAll(caches)
				return runKV(t, m, caches, ids, 0, len(ids), 16, 1)
			}
			base := run(m)
			m.loopOmega = 0.3
			guided := run(m)
			m.loopOmega = 0
			if again := run(m); !slices.Equal(again, base) {
				t.Fatalf("omega 0 after a guided run differs by %g", maxRelDiff(again, base))
			}
			if d := maxRelDiff(guided, base); d == 0 || math.IsNaN(d) {
				t.Fatalf("omega 0.3 moved the logits by %g", d)
			}

			short, err := c.withPasses(2)
			if err != nil {
				t.Fatal(err)
			}
			m2 := loadTiny(t, short, tensors)
			trained, _ := c.executionPlan()
			if len(m2.plan) != len(trained)-(short.Loop.End-short.Loop.Start) {
				t.Fatalf("2-pass plan has %d visits", len(m2.plan))
			}
			two := run(m2)
			if d := maxRelDiff(two, base); d == 0 || math.IsNaN(d) {
				t.Fatalf("2 passes moved the logits by %g", d)
			}
			for _, v := range two {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatal("2-pass logits are not finite")
				}
			}
			m2.loopOmega = 0.3
			if d := maxRelDiff(run(m2), two); d == 0 || math.IsNaN(d) {
				t.Fatalf("omega 0.3 at 2 passes moved the logits by %g", d)
			}
		})
	})
}
