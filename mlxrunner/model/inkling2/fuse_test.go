package inkling2

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// withFuse runs f with OLLAMA_INKLING_FUSE switched on or off.
func withFuse(on bool, f func()) {
	saved := fuseKernels
	fuseKernels = on
	defer func() { fuseKernels = saved }()
	f()
}

// fuseCompare runs the same prompt unfused and fused and requires equal
// logits bit for bit.
func fuseCompare(t *mlxtest.T, name string, run func() []float32) {
	t.Helper()
	var off, on []float32
	withFuse(false, func() { off = run() })
	withFuse(true, func() { on = run() })
	if len(off) == 0 || len(off) != len(on) {
		t.Fatalf("%s: %d logits unfused, %d fused", name, len(off), len(on))
	}
	if !slices.Equal(on, off) {
		t.Fatalf("%s: fused logits differ (max |diff| %g)", name, maxAbsDiff(on, off))
	}
}

func requireMetalCompile(t *mlxtest.T) {
	if !mlx.MetalIsAvailable() {
		t.Skip("the fused kernels run on Metal only")
	}
	mlx.EnableCompile()
}

// The resident tiny oQ model (affine experts, every layer kind, three loop
// passes): prefill, short verify blocks and single-token decode give the same
// logits with fusion on and off.
func TestFuseResidentLogitsBitIdentical(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			requireMetalCompile(t)
			for _, c := range []textConfig{tinyOQConfig(), tinyKVConfig()} {
				quantized, _ := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, 5, 0.15)), tinyOQSpecs(c))
				m := loadTiny(t, c, quantized)
				if m.Layers[0].FeedForwardNormF32 == nil || m.EmbedNormF32 == nil || m.Layers[0].AttentionNormF32[0] != m.Layers[0].AttentionNormF32[2] {
					t.Fatal("norm weights were not hoisted (or a local layer's shared norm was copied twice)")
				}
				ids := tinyKVStream(120)
				fuseCompare(t, "prefill + decode", func() []float32 { return runPrompt(t, m, ids[:40], 30) })
				fuseCompare(t, "chunked prefill, verify blocks, decode", func() []float32 {
					caches := m.NewCaches()
					defer freeAll(caches)
					var out []float32
					out = append(out, runKV(t, m, caches, ids, 0, 96, 64)...)
					out = append(out, runKV(t, m, caches, ids, 96, 112, 8)...)
					out = append(out, runKV(t, m, caches, ids, 112, 116, 4)...)
					return append(out, runKV(t, m, caches, ids, 116, 120, 1)...)
				})
			}
		})
	})
}

// The SSD expert cache with NVFP4 and affine layers, in exact and threshold
// mode, with the prefetch router look-ahead, in both NVFP4 modes: the slot
// path's fused epilogues and router give the same logits as unfused.
func TestFuseExpertCacheLogitsBitIdentical(t *testing.T) {
	for _, mode := range []string{nvfp4Act, nvfp4Weight} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv(envNVFP4, mode)
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					requireMetalCompile(t)
					c := tinyOQConfig()
					f := newNVFP4CacheFixture(t, dir, c, 7)
					r := rand.New(rand.NewPCG(9, 1))
					long := randomPrompt(r, 100, c.UnpaddedVocab)
					for _, em := range []expertMode{expertModeExact, expertModeThreshold} {
						cfg := f.config(em, 3)
						cfg.Prefetch.Predictor = prefetchRouter
						// A fresh cache per run: threshold routing depends on residency.
						fuseCompare(t, em.String()+" short prefill", func() []float32 { return runPrompt(t, f.cached(t, cfg), tinyPrompt, 9) })
						fuseCompare(t, em.String()+" grouped prefill", func() []float32 { return runPrompt(t, f.cached(t, cfg), long, 96) })
					}
				})
			})
		})
	}
}

// A slot bank at the real model's widths (2304 hidden, 1152 expert width,
// NVFP4 act mode, top-8 of four slots): the compiled gate/up epilogue, which
// unfused runs only on full 128-expert banks, and the fused down epilogue
// give the unfused combine bit for bit.
func TestFuseSlotBankEpiloguesBitIdentical(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			requireMetalCompile(t)
			const slots, hidden, width, topK = 4, 2304, 1152, 8
			g := tensorGen{rand.New(rand.NewPCG(3, 5))}
			bank := func(rows, cols int) expertBank {
				w, s, _ := mlx.Quantize(g.normal(mlx.DTypeBFloat16, 0.05, 0, slots, rows, cols), 16, 4, "nvfp4")
				global := mlx.FromValues([]float32{0.6 * oqNVFP4Denominator, 1.1 * oqNVFP4Denominator, 0.8 * oqNVFP4Denominator, 1.4 * oqNVFP4Denominator}, slots)
				mlx.Eval(w, s, global)
				return expertBank{Weight: w, BlockScales: s, Maxima: global, Denominator: oqNVFP4DenominatorArray()}
			}
			e := routedExperts{
				GateUp: bank(2*width, hidden), Down: bank(hidden, width),
				topK: topK, routeScale: 2, gateCap: 4, upCap: 25, Slots: &expertSlots{},
			}
			for _, rows := range []int{1, 4} {
				flat := g.normal(mlx.DTypeBFloat16, 1, 0, rows, hidden)
				ids := make([]uint32, rows*topK)
				for i := range ids {
					ids[i] = uint32((i*7 + i/topK) % slots)
				}
				indices := mlx.FromValues(ids, rows, topK)
				weights := mlx.SoftmaxAxis(g.normal(mlx.DTypeFloat32, 1, 0, rows, topK), -1, true)
				var off, on []float32
				withFuse(false, func() { off = e.combine(flat, indices, weights, false).AsType(mlx.DTypeFloat32).Floats() })
				withFuse(true, func() { on = e.combine(flat, indices, weights, false).AsType(mlx.DTypeFloat32).Floats() })
				if !slices.Equal(on, off) {
					t.Fatalf("%d rows: fused slot-bank combine differs (max |diff| %g)", rows, maxAbsDiff(on, off))
				}
				if maxAbs(on) == 0 {
					t.Fatalf("%d rows: combine is all zeros", rows)
				}
			}
		})
	})
}

func TestFuseFromEnv(t *testing.T) {
	for v, want := range map[string]bool{"": true, "on": true, "1": true, "off": false, "0": false, "OFF": false} {
		t.Setenv(envFuse, v)
		if got, err := fuseFromEnv(); err != nil || got != want {
			t.Errorf("%s=%q: got %v, %v; want %v", envFuse, v, got, err, want)
		}
	}
	t.Setenv(envFuse, "maybe")
	if _, err := fuseFromEnv(); err == nil {
		t.Errorf("%s=maybe: no error", envFuse)
	}
}
