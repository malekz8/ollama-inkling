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
			for _, rows := range []int{1, 4, 8} {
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
				// The FP32 down projection before the BF16 sum, which could hide
				// a 1-ulp difference, and the gate/up rows that feed it.
				var gateOff, gateOn, downOff, downOn []float32
				withFuse(false, func() {
					weighted := e.gateUpInput(flat, indices, nil, weights, false)
					gateOff = weighted.AsType(mlx.DTypeFloat32).Floats()
					downOff = e.downProject(weighted, indices, false).Floats()
				})
				withFuse(true, func() {
					weighted := e.gateUpInput(flat, indices, nil, weights, false)
					gateOn = weighted.AsType(mlx.DTypeFloat32).Floats()
					downOn = e.downProject(weighted, indices, false).Floats()
				})
				if !slices.Equal(gateOn, gateOff) || !slices.Equal(downOn, downOff) {
					t.Fatalf("%d rows: fused gate/up (max |diff| %g) or down projection (max |diff| %g) differs", rows, maxAbsDiff(gateOn, gateOff), maxAbsDiff(downOn, downOff))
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

// Each fused elementwise kernel against its unfused graph on many values at
// the real widths. Logits-level tests miss 1-ulp differences that the BF16
// roundings absorb, but such a difference can flip a near-tie routing choice
// on real weights (a fused log-sigmoid did, and is not fused).
func TestFuseElementwiseBitIdenticalLargeInputs(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			requireMetalCompile(t)
			g := tensorGen{rand.New(rand.NewPCG(1, 2))}
			same := func(name string, got, want *mlx.Array) {
				t.Helper()
				x, y := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
				n := 0
				for i := range x {
					if x[i] != y[i] {
						n++
					}
				}
				if n != 0 {
					t.Errorf("%s: %d of %d values differ (max |diff| %g)", name, n, len(x), maxAbsDiff(x, y))
				}
			}
			for _, s := range []float32{0.5, 3, 12} {
				logits := g.normal(mlx.DTypeFloat32, s, 0, 64, 128)
				bias := g.normal(mlx.DTypeFloat32, 0.02, 0, 128)
				same("router selection", compiledSelection(logits, bias)[0], routerSelectionGraph(logits, bias))
				vocab := g.normal(mlx.DTypeFloat32, 10*s, 0, 4, 200058)
				same("softcap", compiledSoftcap(30)(vocab)[0], softcap(vocab, 30))
				gate, up := g.normal(mlx.DTypeBFloat16, s, 0, 8, 8, 1, 1152), g.normal(mlx.DTypeBFloat16, s, 0, 8, 8, 1, 1152)
				scores := g.normal(mlx.DTypeFloat32, 0.1, 0.2, 8, 8)
				same("swiglu", compiledSwiGLU(4, 25, mlx.DTypeBFloat16)(gate, up, scores)[0],
					weightedSwiGLU(gate.AsType(mlx.DTypeFloat32), up.AsType(mlx.DTypeFloat32), scores, 4, 25, mlx.DTypeBFloat16))
				x := g.normal(mlx.DTypeBFloat16, s, 0, 8, 1, 2304)
				window := g.normal(mlx.DTypeBFloat16, s, 0, 8, 4, 2304)
				taps := g.normal(mlx.DTypeBFloat16, 0.3, 0, 4, 2304)
				residual := g.normal(mlx.DTypeFloat32, 3*s, 0, 8, 1, 2304)
				conv := compiledConvTaps(window, x, taps)[0].AsType(mlx.DTypeFloat32)
				same("conv + FP32 add", compiledConvAddF32(window, x, taps, residual)[0], mlx.Add(residual, conv))
				rb := residual.AsType(mlx.DTypeBFloat16)
				same("conv + BF16 add", compiledConvAddBF16(window, x, taps, rb)[0], mlx.Add(rb.AsType(mlx.DTypeFloat32), conv).AsType(mlx.DTypeBFloat16))
			}
		})
	})
}
