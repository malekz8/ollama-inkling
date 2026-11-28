package inkling2

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// tinyLoRA builds random adapter tensors for every layer of c under the
// GGUF names, A [r, in] and B [out, r].
func tinyLoRA(c textConfig, rank int, seed uint64, scale float32) map[string]loraTensor {
	r := rand.New(rand.NewPCG(seed, seed^0x9e37))
	gen := func(rows, cols int) loraTensor {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = scale * float32(r.NormFloat64())
		}
		return loraTensor{rows: rows, cols: cols, values: v}
	}
	out := map[string]loraTensor{}
	for i := range c.NumLayers {
		dim, heads, kvHeads := c.HeadDim, c.Heads, c.KVHeads
		if slices.Contains(c.LocalLayers, i) {
			dim, heads, kvHeads = c.LocalHeadDim, c.LocalHeads, c.LocalKVHeads
		}
		width, kvWidth, h := dim*heads, dim*kvHeads, c.HiddenSize
		for _, t := range []struct {
			name    string
			in, out int
		}{{"attn_q", h, width}, {"attn_k", h, kvWidth}, {"attn_v", h, kvWidth}, {"attn_output", width, h}} {
			base := fmt.Sprintf("blk.%d.%s.weight.lora_", i, t.name)
			out[base+"a"] = gen(rank, t.in)
			out[base+"b"] = gen(t.out, rank)
		}
	}
	return out
}

// mergeLoRA returns publisher tensors with W + s·B·A folded in (FP32, then
// the weight's dtype): the reference an unmerged side path should track.
func mergeLoRA(c textConfig, tensors map[string]*mlx.Array, lora map[string]loraTensor, alpha float32) map[string]*mlx.Array {
	out := make(map[string]*mlx.Array, len(tensors))
	for k, v := range tensors {
		out[k] = v
	}
	names := map[string]string{"attn_q": "wq_du", "attn_k": "wk_dv", "attn_v": "wv_dv", "attn_output": "wo_ud"}
	for i := range c.NumLayers {
		for g, p := range names {
			base := fmt.Sprintf("blk.%d.%s.weight.lora_", i, g)
			a, b := lora[base+"a"], lora[base+"b"]
			key := fmt.Sprintf("%slayers.%d.attn.%s.weight", textPrefix, i, p)
			w := tensors[key]
			A := mlx.FromValues(a.values, a.rows, a.cols)
			B := mlx.FromValues(b.values, b.rows, b.cols)
			s := alpha / float32(a.rows)
			merged := w.AsType(mlx.DTypeFloat32).Add(mlx.MulScalar(B.Matmul(A), s)).AsType(w.DType())
			mlx.Eval(merged)
			out[key] = merged
		}
	}
	return out
}

func layoutLogits(t fataler, m *targetModel, ids []int32, layout []any) []float32 {
	t.Helper()
	b := &batch.Batch{
		InputIDs:   mlx.FromValues(ids, 1, len(ids)),
		SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(ids))},
		Layout: layout,
	}
	var caches []cache.Layer
	hidden, _ := m.Forward(b, caches)
	return m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
}

func TestLoRAOffIsBitIdentical(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			plain := loadTiny(t, c, tensors)
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			for _, n := range []int{5, len(tinyPrompt)} {
				want := tinyLogits(t, plain, tinyPrompt[:n], nil, 0)
				got := tinyLogits(t, adapted, tinyPrompt[:n], nil, 0)
				if !slices.Equal(got, want) {
					t.Fatalf("%d tokens: adapter loaded but off changed the logits (max diff %g)", n, maxAbsDiff(got, want))
				}
				// A layout naming no adapter is off as well.
				got = layoutLogits(t, adapted, tinyPrompt[:n], []any{nil})
				if !slices.Equal(got, want) {
					t.Fatalf("%d tokens: nil layout changed the logits", n)
				}
			}
		})
	})
}

// TestLoRAMatchesMergedWeights checks each attention layer against weights
// with the adapter merged in. Whole-model logits are not compared: in a tiny
// random MoE, BF16 rounding differences between merged and unmerged weights
// flip expert choices and swamp the comparison.
func TestLoRAMatchesMergedWeights(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			lora := tinyLoRA(c, 4, 7, 0.2)
			const alpha = 8
			merged := loadTiny(t, c, mergeLoRA(c, tensors, lora, alpha))
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("pi", lora, alpha); err != nil {
				t.Fatal(err)
			}
			layout, salt, err := adapted.AdapterLayout("pi")
			if err != nil || salt&(1<<31) == 0 {
				t.Fatalf("AdapterLayout: %v salt %#x", err, salt)
			}
			if _, _, err := adapted.AdapterLayout("nope"); err == nil {
				t.Fatal("unknown adapter accepted")
			}
			g := tensorGen{rand.New(rand.NewPCG(3, 5))}
			for _, n := range []int{1, 5} {
				x := g.normal(mlx.DTypeBFloat16, 1, 0, 1, n, c.HiddenSize)
				ids := mlx.Zeros(mlx.DTypeInt32, 1, n)
				on := &batch.Batch{InputIDs: ids, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}, Layout: []any{layout}}
				off := &batch.Batch{InputIDs: ids, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}}
				for li := range c.NumLayers {
					am, aa := merged.Layers[li].Attention, adapted.Layers[li].Attention
					// Same array for q, k and v (fused path) and separate arrays.
					for _, k := range []*mlx.Array{x, mlx.MulScalar(x, 1)} {
						want := am.forward(x, k, k, off, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						got := aa.forward(x, k, k, on, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						base := aa.forward(x, k, k, off, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						shift, diff := maxAbsDiff(want, base), maxAbsDiff(got, want)
						if shift < 0.05 {
							t.Fatalf("layer %d: adapter barely moves the attention output (%.4f)", li, shift)
						}
						if diff > 0.03*shift+0.01 {
							t.Fatalf("layer %d, %d tokens: side path differs from merged weights by %.4f (adapter shift %.4f)", li, n, diff, shift)
						}
					}
				}
			}
		})
	})
}

func TestLoRAMixedRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			layout, _, _ := adapted.AdapterLayout("pi")
			ids := tinyPrompt[:6]
			two := func(l []any) []float32 {
				b := &batch.Batch{
					InputIDs:   mlx.FromValues(append(slices.Clone(ids), ids...), 2, len(ids)),
					SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{int32(len(ids)), int32(len(ids))},
					Layout: l,
				}
				hidden, _ := adapted.Forward(b, nil)
				return adapted.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
			}
			half := len(ids) * c.UnpaddedVocab
			off, on, mixed := two(nil), two([]any{layout, layout}), two([]any{layout, nil})
			if slices.Equal(off[:half], on[:half]) {
				t.Fatal("adapter rows match plain rows")
			}
			if !slices.Equal(mixed[half:], off[half:]) {
				t.Errorf("plain row in a mixed batch changed (max diff %g)", maxAbsDiff(mixed[half:], off[half:]))
			}
			if d := maxAbsDiff(mixed[:half], on[:half]); d > 1e-2 {
				t.Errorf("adapter row in a mixed batch differs from an all-adapter batch by %g", d)
			}
		})
	})
}

// The runner keeps loaded arrays alive through mlx.Collect, which walks only
// exported fields: every adapter array must be reachable that way.
func TestLoRAArraysSurviveTheLoadScope(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			m := loadTiny(t, c, tinyPublisherTensors(c, 1, 0.15))
			before := len(mlx.Collect(m))
			if err := m.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			// 4 pairs (8 arrays) per layer plus the fused q/k/v A per layer.
			if got, want := len(mlx.Collect(m))-before, c.NumLayers*9; got != want {
				t.Fatalf("mlx.Collect sees %d adapter arrays, want %d", got, want)
			}
		})
	})
}

func TestLoRAShapeMismatchRejected(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			m := loadTiny(t, c, tinyPublisherTensors(c, 1, 0.15))
			lora := tinyLoRA(c, 4, 7, 0.2)
			lora["blk.0.attn_q.weight.lora_a"] = loraTensor{rows: 4, cols: 3, values: make([]float32, 12)}
			if err := m.attachLoRA("pi", lora, 8); err == nil {
				t.Fatal("mismatched adapter accepted")
			}
		})
	})
}

// writeLoRAGGUF writes a minimal llama.cpp-style adapter GGUF (F16 tensors).
func writeLoRAGGUF(t *testing.T, path string, tensors map[string]loraTensor, alpha float32) {
	t.Helper()
	var buf []byte
	u32 := func(v uint32) { buf = binary.LittleEndian.AppendUint32(buf, v) }
	u64 := func(v uint64) { buf = binary.LittleEndian.AppendUint64(buf, v) }
	str := func(s string) { u64(uint64(len(s))); buf = append(buf, s...) }
	names := make([]string, 0, len(tensors))
	for k := range tensors {
		names = append(names, k)
	}
	slices.Sort(names)
	buf = append(buf, "GGUF"...)
	u32(3)
	u64(uint64(len(names)))
	u64(3)
	str("general.architecture")
	u32(8)
	str("inkling2_loop")
	str("adapter.type")
	u32(8)
	str("lora")
	str("adapter.lora.alpha")
	u32(6)
	u32(math.Float32bits(alpha))
	var data []byte
	for _, n := range names {
		tt := tensors[n]
		str(n)
		u32(2)
		u64(uint64(tt.cols))
		u64(uint64(tt.rows))
		u32(1)
		u64(uint64(len(data)))
		for _, v := range tt.values {
			data = binary.LittleEndian.AppendUint16(data, floatToHalf(v))
		}
		for len(data)%32 != 0 {
			data = append(data, 0)
		}
	}
	for len(buf)%32 != 0 {
		buf = append(buf, 0)
	}
	buf = append(buf, data...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func floatToHalf(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23&0xff) - 127 + 15
	mant := b & 0x7fffff
	switch {
	case exp <= 0:
		return sign
	case exp >= 31:
		return sign | 0x7c00
	}
	// Round to nearest even.
	h := uint32(exp)<<10 | mant>>13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++
	}
	return sign | uint16(h)
}

func TestLoRAGGUFRoundTrip(t *testing.T) {
	c := tinyOQConfig()
	want := tinyLoRA(c, 4, 3, 0.2)
	path := filepath.Join(t.TempDir(), "lora.gguf")
	writeLoRAGGUF(t, path, want, 8)
	got, alpha, err := readLoRAGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	if alpha != 8 || len(got) != len(want) {
		t.Fatalf("alpha %v, %d tensors; want 8, %d", alpha, len(got), len(want))
	}
	for k, w := range want {
		g := got[k]
		if g.rows != w.rows || g.cols != w.cols {
			t.Fatalf("%s: shape %dx%d, want %dx%d", k, g.rows, g.cols, w.rows, w.cols)
		}
		for i := range w.values {
			if math.Abs(float64(g.values[i]-w.values[i])) > 1e-3*math.Max(1, math.Abs(float64(w.values[i]))) {
				t.Fatalf("%s[%d] = %v, want %v", k, i, g.values[i], w.values[i])
			}
		}
	}
	for _, v := range []float32{0, 1, -2.5, 6.2e-5, 65504} {
		if back := halfToFloat(floatToHalf(v)); math.Abs(float64(back-v)) > 1e-3*math.Max(1e-4, math.Abs(float64(v))) {
			t.Errorf("half round trip %v -> %v", v, back)
		}
	}
}

// TestPiAdapterFile checks the downloaded harness-hub adapter when present.
func TestPiAdapterFile(t *testing.T) {
	home, _ := os.UserHomeDir()
	path := filepath.Join(home, "models/Inkling-2-Mini-pi-lora/Inkling-2-Mini-pi-lora-F16.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skip("adapter not downloaded")
	}
	tensors, alpha, err := readLoRAGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	if alpha != 64 || len(tensors) != 192 {
		t.Fatalf("alpha %v, %d tensors; want 64, 192", alpha, len(tensors))
	}
	q := tensors["blk.5.attn_q.weight.lora_b"]
	if q.rows != 3072 || q.cols != 32 {
		t.Fatalf("blk.5 q lora_b is %dx%d, want 3072x32", q.rows, q.cols)
	}
	var sum float64
	for _, v := range q.values {
		sum += math.Abs(float64(v))
	}
	if sum == 0 || math.IsNaN(sum) {
		t.Fatalf("blk.5 q lora_b sum |v| = %v", sum)
	}
}
