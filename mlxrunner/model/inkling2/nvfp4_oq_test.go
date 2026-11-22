package inkling2

import (
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var nvfp4TestIndices = []int32{
	0, 5, 1, 7, 2, 3, 4, 6, 5, 0, 7, 1, 3, 2, 6, 4,
	1, 1, 0, 2, 7, 7, 4, 3, 6, 5, 2, 0, 3, 6, 5, 4,
}

// An oQ NVFP4 bank (global scale = amax * 2688 / denominator, denominator
// 2688) computes the publisher bank's outer scale, and its weight-only form
// matches MLX's own dequantization with the same global scale.
func TestOQNVFP4BankMatchesPublisher(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const experts, rows, width, topK = 8, 48, 128, 2
			g := tensorGen{rand.New(rand.NewPCG(11, 3))}
			for _, tokens := range []int{2, 16} {
				x := g.normal(mlx.DTypeBFloat16, 1, 0, tokens, 1, 1, width)
				indices := mlx.FromValues(nvfp4TestIndices[:tokens*topK], tokens, topK)
				dense := g.normal(mlx.DTypeBFloat16, 0.1, 0, experts, rows, width)
				w, s, _ := mlx.Quantize(dense, 16, 4, "nvfp4")
				amax := mlx.FromValues([]float32{1.5, 2, 0.75, 3, 1, 2.5, 1.25, 4}, experts)
				den := mlx.FromValues([]float32{3.5}, 1)
				global := mlx.Div(mlx.MulScalar(amax, oqNVFP4Denominator), den)
				publisher := expertBank{Weight: w, BlockScales: s, Maxima: amax, Denominator: den}
				oq := expertBank{Weight: w, BlockScales: s, Maxima: global, Denominator: oqNVFP4DenominatorArray()}
				want := publisher.project(x, indices, nil, false).AsType(mlx.DTypeFloat32).Floats()
				got := oq.project(x, indices, nil, false).AsType(mlx.DTypeFloat32).Floats()
				if diff, scale := maxAbsDiff(got, want), maxAbs(want); diff > 0.005*scale {
					t.Errorf("%d tokens: oQ NVFP4 bank differs from the publisher bank by %g (max %g)", tokens, diff, scale)
				}

				oq.WeightOnly = true
				reference := expertBank{Weight: mlx.Dequantize(w, s, nil, 16, 4, "nvfp4", global).AsType(mlx.DTypeBFloat16)}
				want = reference.project(x, indices, nil, false).AsType(mlx.DTypeFloat32).Floats()
				got = oq.project(x, indices, nil, false).AsType(mlx.DTypeFloat32).Floats()
				if diff, scale := maxAbsDiff(got, want), maxAbs(want); diff > 0.01*scale {
					t.Errorf("%d tokens: weight-only NVFP4 bank differs from its dequantization by %g (max %g)", tokens, diff, scale)
				}
			}
		})
	})
}

// newNVFP4CacheFixture is the cache fixture with the experts of the even
// layers stored as oQ4e stores its first 20 layers: NVFP4 codes and scales
// in the weight's blob and the per-expert global scale in a blob of its own.
// The odd layers keep the affine banks, like oQ4e's last four layers.
func newNVFP4CacheFixture(t *mlxtest.T, dir string, c textConfig, seed uint64) *cacheFixture {
	t.Helper()
	specs := tinyOQSpecs(c)
	nvfp4 := func(layer int) bool { return layer%2 == 0 }
	for i := range c.NumLayers {
		if nvfp4(i) {
			for _, bank := range []string{"w13", "w2"} {
				delete(specs, fmt.Sprintf("model.layers.%d.mlp.experts.%s", i, bank))
			}
		}
	}
	quantized, _ := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, seed, 0.15)), specs)
	r := rand.New(rand.NewPCG(seed, 17))
	f := &cacheFixture{c: c, quantized: quantized, rest: map[string]*mlx.Array{}, blobs: map[string]string{}}
	banks := map[string]bool{}
	for i := range c.NumLayers {
		var bytes int64
		for _, bank := range []string{"w13", "w2"} {
			base := expertBankName(i, bank)
			path := filepath.Join(dir, fmt.Sprintf("layer%d-%s.safetensors", i, bank))
			var arrays map[string]*mlx.Array
			if nvfp4(i) {
				w, s, _ := mlx.Quantize(quantized[base], 16, 4, "nvfp4")
				scales := make([]float32, c.Experts)
				for e := range scales {
					scales[e] = oqNVFP4Denominator * (0.5 + r.Float32())
				}
				global := mlx.FromValues(scales, c.Experts)
				mlx.Eval(w, s, global)
				name := oqGlobalScaleName(base)
				quantized[base], quantized[base+"_scale"], quantized[name] = w, s, global
				banks[base], banks[base+"_scale"], banks[name] = true, true, true
				globalPath := filepath.Join(dir, fmt.Sprintf("layer%d-%s-global.safetensors", i, bank))
				if err := mlx.SaveSafetensors(globalPath, map[string]*mlx.Array{name: global}); err != nil {
					t.Fatal(err)
				}
				f.blobs[name] = globalPath
				bytes += int64(global.NumBytes() / c.Experts)
				arrays = map[string]*mlx.Array{base: w, base + ".scale": s}
			} else {
				banks[base], banks[base+"_scale"], banks[base+"_qbias"] = true, true, true
				arrays = map[string]*mlx.Array{base: quantized[base], base + ".scale": quantized[base+"_scale"], base + ".bias": quantized[base+"_qbias"]}
			}
			if err := mlx.SaveSafetensors(path, arrays); err != nil {
				t.Fatal(err)
			}
			f.blobs[base] = path
			for _, a := range arrays {
				bytes += int64(a.NumBytes() / c.Experts)
			}
		}
		f.perExpert = append(f.perExpert, bytes)
	}
	for name, value := range quantized {
		if !banks[name] {
			f.rest[name] = value
		}
	}
	return f
}

// The SSD expert cache in exact mode reproduces the fully resident model
// with mixed NVFP4 and affine layers, in both NVFP4 modes, with and without
// prefetch.
func TestExpertCacheNVFP4ExactMatchesResident(t *testing.T) {
	for _, mode := range []string{nvfp4Act, nvfp4Weight} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv(envNVFP4, mode)
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := tinyOQConfig()
					f := newNVFP4CacheFixture(t, dir, c, 7)
					ref := loadTiny(t, c, f.quantized)
					if bank := ref.Layers[0].FeedForward.GateUp; bank.Maxima == nil || bank.affine() || bank.WeightOnly != (mode == nvfp4Weight) {
						t.Fatalf("layer 0 did not load as an NVFP4 bank in %s mode: %+v", mode, bank)
					}
					if !ref.Layers[1].FeedForward.GateUp.affine() {
						t.Fatalf("layer 1 did not load as an affine bank")
					}
					r := rand.New(rand.NewPCG(9, 1))
					long := randomPrompt(r, 100, c.UnpaddedVocab)
					for _, prefetch := range []prefetchPredictor{prefetchOff, prefetchRouter} {
						cfg := f.config(expertModeExact, 3)
						cfg.Prefetch.Predictor = prefetch
						m := f.cached(t, cfg)
						skipped := m.SkippedTensorNames()
						if name := oqGlobalScaleName(expertBankName(0, "w13")); !slices.Contains(skipped, name) {
							t.Fatalf("global scale %s is not skipped at load: %v", name, skipped)
						}
						for _, tc := range []struct {
							name    string
							ids     []int32
							prefill int
						}{
							{"short prefill", tinyPrompt, 9},
							{"one-token prefill", tinyPrompt[:5], 1},
							{"grouped prefill", long, 96},
						} {
							want := runPrompt(t, ref, tc.ids, tc.prefill)
							got := runPrompt(t, m, tc.ids, tc.prefill)
							if !slices.Equal(got, want) {
								t.Fatalf("%s, prefetch %v: exact cache logits differ from the resident model (max |diff| %g)", tc.name, prefetch, maxAbsDiff(got, want))
							}
						}
						if s := m.experts.Stats(); s.Misses == 0 || s.BytesRead == 0 {
							t.Fatalf("prefetch %v: expected misses and reads: %+v", prefetch, s)
						}
					}
				})
			})
		})
	}
}
