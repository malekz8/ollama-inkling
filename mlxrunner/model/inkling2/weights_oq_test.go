package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// fataler is the part of testing.TB the helpers use; mlxtest.T provides it.
type fataler interface {
	Helper()
	Fatal(args ...any)
	Fatalf(format string, args ...any)
}

// tinyOQConfig has one local and one global layer before a two-layer loop
// core (one local, one global) that runs three times, then a local and a
// global layer after it. Residual blocks close every two layers so the core
// sits on block boundaries.
func tinyOQConfig() textConfig {
	return textConfig{
		NumLayers: 6, LocalLayers: []int{0, 2, 4}, ResidualBlockSize: 2, NormalizeResidualValues: true,
		Loop:       &loopConfig{Start: 2, End: 4, Passes: 3, GateRank: 4},
		HiddenSize: 64, VocabSize: 96, UnpaddedVocab: 90, Context: 1024,
		HeadDim: 16, Heads: 4, KVHeads: 2,
		LocalHeadDim: 32, LocalHeads: 2, LocalKVHeads: 1,
		RelativeDim: 4, RelativeRange: 16, Window: 8, ConvTaps: 4,
		Experts: 8, TopK: 2, ExpertWidth: 64,
		NormEps: 1e-6, QKClip: 5.66, RelativeClip: 8, LogFloor: 4, LogAlpha: 0.1,
		RouteScale: 2, GateCap: 4, UpCap: 25, LogitCap: 30,
		GateBias: true, ValueNorm: true,
	}
}

func newTinyModel(t fataler, c textConfig) *targetModel {
	t.Helper()
	if err := c.validate(); err != nil {
		t.Fatal(err)
	}
	plan, err := c.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	return &targetModel{config: c, plan: plan}
}

type tensorGen struct{ r *rand.Rand }

func (g tensorGen) normal(dtype mlx.DType, scale, offset float32, shape ...int) *mlx.Array {
	n := 1
	for _, d := range shape {
		n *= d
	}
	values := make([]float32, n)
	for i := range values {
		values[i] = offset + scale*float32(g.r.NormFloat64())
	}
	return mlx.FromValues(values, shape...).AsType(dtype)
}

// tinyPublisherTensors builds a random publisher-layout checkpoint under the
// names the manifest loader produces (".scale" suffixes become "_scale").
// Following the source checkpoint, the residual and loop queries and the
// router bias are FP32 and everything else is BF16.
func tinyPublisherTensors(c textConfig, seed uint64, weightScale float32) map[string]*mlx.Array {
	g := tensorGen{rand.New(rand.NewPCG(seed, 7))}
	const bf16, f32 = mlx.DTypeBFloat16, mlx.DTypeFloat32
	h, k := c.HiddenSize, c.ConvTaps
	w := func(shape ...int) *mlx.Array { return g.normal(bf16, weightScale, 0, shape...) }
	norm := func() *mlx.Array { return g.normal(bf16, 0.1, 1, h) }
	t := map[string]*mlx.Array{}
	p := textPrefix
	t[p+"embed.weight"] = g.normal(bf16, 1, 0, c.VocabSize, h)
	t[p+"unembed.weight"] = w(c.VocabSize, h)
	t[p+"embed_norm.weight"] = norm()
	t[p+"norm.weight"] = norm()
	t[p+"attn_res.output_query"] = g.normal(f32, 0.5, 0, h)
	core := c.Loop.End - c.Loop.Start
	t[p+"middle_cycle_cross_pass_queries"] = g.normal(f32, 0.5, 0, 2*core, h)
	t[p+"middle_cycle_cross_pass_kv_queries"] = g.normal(f32, 0.5, 0, 2*core, h)
	for i := range c.NumLayers {
		local := slices.Contains(c.LocalLayers, i)
		dim, heads, kvHeads, extent := c.HeadDim, c.Heads, c.KVHeads, c.RelativeRange
		if local {
			dim, heads, kvHeads, extent = c.LocalHeadDim, c.LocalHeads, c.LocalKVHeads, c.Window
		}
		width, kvWidth := dim*heads, dim*kvHeads
		l := fmt.Sprintf("%slayers.%d.", p, i)
		t[l+"attn.wq_du.weight"] = w(width, h)
		t[l+"attn.wk_dv.weight"] = w(kvWidth, h)
		t[l+"attn.wv_dv.weight"] = w(kvWidth, h)
		t[l+"attn.wr_du.weight"] = w(heads*c.RelativeDim, h)
		t[l+"attn.gate_attn.weight"] = w(width, h)
		t[l+"attn.attn_sink_proj.weight"] = w(heads, h)
		t[l+"attn.wo_ud.weight"] = w(h, width)
		t[l+"attn.rel_logits_proj.proj"] = w(c.RelativeDim, extent)
		t[l+"attn.q_l2_clip_scale"] = g.normal(bf16, 0.1, 1, heads, dim)
		t[l+"attn.rel_l2_clip_scale"] = g.normal(bf16, 0.1, 1, heads, c.RelativeDim)
		if local {
			t[l+"attn.k_sconv.weight"] = g.normal(bf16, 0.3, 0, kvWidth, 1, k)
			t[l+"attn.v_sconv.weight"] = g.normal(bf16, 0.3, 0, kvWidth, 1, k)
			t[l+"attn_norm.weight"] = norm()
		} else {
			for _, n := range []string{"k", "v"} {
				t[l+"attn."+n+"_sconv.static_w"] = g.normal(bf16, 0.3, 0, k, kvWidth)
				t[l+"attn."+n+"_sconv.weight_proj"] = g.normal(bf16, 0.05, 0, kvHeads*k, h)
			}
			for _, n := range []string{"q", "k", "v"} {
				t[l+n+"_input_norm.weight"] = norm()
			}
		}
		t[l+"attn_sconv.weight"] = g.normal(bf16, 0.3, 0, h, 1, k)
		t[l+"mlp_sconv.weight"] = g.normal(bf16, 0.3, 0, h, 1, k)
		t[l+"mlp_norm.weight"] = norm()
		t[l+"mlp.gate.weight"] = g.normal(bf16, 0.3, 0, c.Experts, h)
		t[l+"mlp.gate.bias"] = g.normal(f32, 0.2, 0, c.Experts)
		t[l+"mlp.experts.w13_weight"] = w(c.Experts, 2*c.ExpertWidth, h)
		t[l+"mlp.experts.w2_weight"] = w(c.Experts, h, c.ExpertWidth)
		if i > 0 {
			shape := []int{3, h}
			if local {
				shape = []int{h}
			}
			t[fmt.Sprintf("%sattn_res.attn_queries.%d", p, i-1)] = g.normal(f32, 0.5, 0, shape...)
		}
		t[fmt.Sprintf("%sattn_res.mlp_queries.%d", p, i)] = g.normal(f32, 0.5, 0, h)
		if i >= c.Loop.Start && i < c.Loop.End {
			for _, m := range loopInputs {
				stem := l + "controllers." + m + "."
				t[stem+"down_weight"] = w(c.Loop.GateRank, 2*h)
				t[stem+"gain_weight"] = w(h, c.Loop.GateRank)
				t[stem+"forget_weight"] = w(h, c.Loop.GateRank)
			}
		}
	}
	return t
}

// packOQ mirrors oMLX's sanitizer (omlx/patches/inkling2/oq_layout.py
// sanitizer, _map_layer, and loader.py _loop_controllers and
// _loop_message_queries) before quantization. It fails if any publisher
// tensor is left unmapped, as the reference does.
func packOQ(t fataler, c textConfig, publisher map[string]*mlx.Array) map[string]*mlx.Array {
	t.Helper()
	src := make(map[string]*mlx.Array, len(publisher))
	for name, value := range publisher {
		src[name] = value
	}
	pop := func(name string) *mlx.Array {
		value, ok := src[name]
		if !ok {
			t.Fatalf("packOQ: missing %s", name)
		}
		delete(src, name)
		return value
	}
	const f32 = mlx.DTypeFloat32
	h, k := c.HiddenSize, c.ConvTaps
	p := textPrefix
	out := map[string]*mlx.Array{
		"model.embed.weight":      pop(p + "embed.weight"),
		"model.embed_norm.weight": pop(p + "embed_norm.weight"),
		"model.norm.weight":       pop(p + "norm.weight"),
		"lm_head.weight":          pop(p + "unembed.weight"),
		"model.final_input.query": pop(p+"attn_res.output_query").Reshape(-1, h).AsType(f32),
	}
	for i := range c.NumLayers {
		pre := fmt.Sprintf("model.layers.%d.", i)
		if i > 0 {
			out[pre+"attn_input.query"] = pop(fmt.Sprintf("%sattn_res.attn_queries.%d", p, i-1)).Reshape(-1, h).AsType(f32)
		}
		out[pre+"mlp_input.query"] = pop(fmt.Sprintf("%sattn_res.mlp_queries.%d", p, i)).Reshape(-1, h).AsType(f32)
		d := func(rest string) *mlx.Array { return pop(fmt.Sprintf("%slayers.%d.%s", p, i, rest)) }
		if _, global := src[fmt.Sprintf("%slayers.%d.attn.k_sconv.static_w", p, i)]; !global {
			out[pre+"attn.in_proj.weight"] = mlx.Concatenate([]*mlx.Array{
				d("attn.wq_du.weight"), d("attn.wk_dv.weight"), d("attn.wv_dv.weight"),
				d("attn.wr_du.weight"), d("attn.gate_attn.weight"), d("attn.attn_sink_proj.weight"),
			}, 0)
			out[pre+"attn.k_conv"] = d("attn.k_sconv.weight").Reshape(-1, k)
			out[pre+"attn.v_conv"] = d("attn.v_sconv.weight").Reshape(-1, k)
			out[pre+"attn_norm.weight"] = d("attn_norm.weight")
		} else {
			out[pre+"attn.q_proj.weight"] = mlx.Concatenate([]*mlx.Array{
				d("attn.wq_du.weight"), d("attn.wr_du.weight"), d("attn.gate_attn.weight"), d("attn.attn_sink_proj.weight"),
			}, 0)
			out[pre+"attn.k_proj.weight"] = mlx.Concatenate([]*mlx.Array{d("attn.wk_dv.weight"), d("attn.k_sconv.weight_proj")}, 0)
			out[pre+"attn.v_proj.weight"] = mlx.Concatenate([]*mlx.Array{d("attn.wv_dv.weight"), d("attn.v_sconv.weight_proj")}, 0)
			out[pre+"attn.k_static"] = d("attn.k_sconv.static_w")
			out[pre+"attn.v_static"] = d("attn.v_sconv.static_w")
			for _, n := range []string{"q", "k", "v"} {
				out[pre+n+"_input_norm.weight"] = d(n + "_input_norm.weight")
			}
		}
		out[pre+"attn.o_proj.weight"] = d("attn.wo_ud.weight")
		out[pre+"attn.q_scale"] = d("attn.q_l2_clip_scale")
		out[pre+"attn.r_scale"] = d("attn.rel_l2_clip_scale")
		out[pre+"attn.rel_proj"] = d("attn.rel_logits_proj.proj")
		out[pre+"attn_conv"] = d("attn_sconv.weight").Reshape(h, k)
		out[pre+"mlp_conv"] = d("mlp_sconv.weight").Reshape(h, k)
		out[pre+"mlp_norm.weight"] = d("mlp_norm.weight")
		out[pre+"mlp.router_weight"] = d("mlp.gate.weight").AsType(f32)
		out[pre+"mlp.router_bias"] = d("mlp.gate.bias").AsType(f32)
		out[pre+"mlp.experts.w13.weight"] = d("mlp.experts.w13_weight")
		out[pre+"mlp.experts.w2.weight"] = d("mlp.experts.w2_weight")
		if _, looped := src[fmt.Sprintf("%slayers.%d.controllers.attn.down_weight", p, i)]; looped {
			var downs, gates []*mlx.Array
			for _, m := range loopInputs {
				down := d("controllers." + m + ".down_weight").AsType(f32)
				rank := down.Dim(0)
				downs = append(downs, down.Reshape(rank, 2, -1).Transpose(1, 2, 0))
				gain := d("controllers." + m + ".gain_weight").AsType(f32)
				forget := d("controllers." + m + ".forget_weight").AsType(f32)
				gates = append(gates, mlx.Concatenate([]*mlx.Array{gain.Transpose(1, 0), forget.Transpose(1, 0)}, 1))
			}
			out[pre+"loop_down"] = mlx.Stack(downs, 0)
			out[pre+"loop_gain_forget"] = mlx.Stack(gates, 0)
		}
	}
	q := pop(p + "middle_cycle_cross_pass_queries")
	kv := pop(p + "middle_cycle_cross_pass_kv_queries")
	row := func(x *mlx.Array, i int) *mlx.Array { return x.Slice(mlx.Slice(i, i+1), mlx.Slice()) }
	for i, idx := 0, c.Loop.Start; idx < c.Loop.End; i, idx = i+1, idx+1 {
		rows := []*mlx.Array{row(q, 2*i), row(kv, 2*i), row(kv, 2*i+1), row(q, 2*i+1)}
		out[fmt.Sprintf("model.layers.%d.loop_message.query", idx)] = mlx.Concatenate(rows, 0).AsType(f32)
	}
	if len(src) != 0 {
		t.Fatalf("packOQ left %d publisher tensors unmapped", len(src))
	}
	// Materialize the packed checkpoint so loads share no graph with the source.
	values := make([]*mlx.Array, 0, len(out))
	for _, v := range out {
		values = append(values, v)
	}
	mlx.Eval(values...)
	return out
}

type affineSpec struct{ bits, groupSize int }

// quantizeOQ quantizes the oQ projections as oQ does, under the names the
// manifest loader produces for an imported blob (".weight", "_scale",
// "_qbias"). It returns the quantized checkpoint and, for comparison, the same
// checkpoint with each quantized weight replaced by its BF16 dequantization.
func quantizeOQ(tensors map[string]*mlx.Array, specs map[string]affineSpec) (quantized, dequantized map[string]*mlx.Array) {
	quantized = make(map[string]*mlx.Array, len(tensors))
	dequantized = make(map[string]*mlx.Array, len(tensors))
	var values []*mlx.Array
	for name, value := range tensors {
		base, ok := strings.CutSuffix(name, ".weight")
		spec, quantize := specs[base]
		if !ok || !quantize {
			quantized[name], dequantized[name] = value, value
			continue
		}
		w, s, b := mlx.Quantize(value, spec.groupSize, spec.bits, "affine")
		quantized[name], quantized[name+"_scale"], quantized[name+"_qbias"] = w, s, b
		dequantized[name] = mlx.Dequantize(w, s, b, spec.groupSize, spec.bits, "affine", nil).AsType(mlx.DTypeBFloat16)
		values = append(values, w, s, b, dequantized[name])
	}
	mlx.Eval(values...)
	return quantized, dequantized
}

func tinyLogits(t fataler, m *targetModel, ids []int32, caches []cache.Layer, offset int32) []float32 {
	t.Helper()
	b := &batch.Batch{
		InputIDs:   mlx.FromValues(ids, 1, len(ids)),
		SeqOffsets: []int32{offset}, SeqQueryLens: []int32{int32(len(ids))},
	}
	hidden, _ := m.Forward(b, caches)
	return m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
}

var tinyPrompt = []int32{3, 17, 42, 5, 88, 1, 60, 23, 9, 71, 30, 2}

func loadTiny(t fataler, c textConfig, tensors map[string]*mlx.Array) *targetModel {
	t.Helper()
	m := newTinyModel(t, c)
	if err := m.LoadWeights(tensors); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestOQLayoutMatchesPublisher(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			publisher := tinyPublisherTensors(c, 1, 0.15)
			oq := packOQ(t, c, publisher)
			if !isOQLayout(oq) || isOQLayout(publisher) {
				t.Fatal("layout detection disagrees with the packed checkpoints")
			}
			want := loadTiny(t, c, publisher)
			got := loadTiny(t, c, oq)
			// Short rows use the tiled projection path; longer prefill the plain one.
			for _, n := range []int{5, len(tinyPrompt)} {
				w := tinyLogits(t, want, tinyPrompt[:n], nil, 0)
				g := tinyLogits(t, got, tinyPrompt[:n], nil, 0)
				if len(w) != n*c.UnpaddedVocab || !slices.Equal(g, w) {
					t.Fatalf("%d tokens: oQ logits differ from the publisher layout (max |diff| %g)", n, maxAbsDiff(g, w))
				}
			}

			// Cached prefill followed by single-token decode.
			decode := func(m *targetModel) []float32 {
				states := m.NewCaches()
				defer func() {
					for _, s := range states {
						s.Free()
					}
				}()
				layers := cache.Layers(states)
				out := tinyLogits(t, m, tinyPrompt[:9], layers, 0)
				for i := 9; i < len(tinyPrompt); i++ {
					out = append(out, tinyLogits(t, m, tinyPrompt[i:i+1], layers, int32(i))...)
				}
				return out
			}
			if w, g := decode(want), decode(got); !slices.Equal(g, w) {
				t.Fatalf("cached decode: oQ logits differ from the publisher layout (max |diff| %g)", maxAbsDiff(g, w))
			}
		})
	})
}

// tinyOQSpecs quantizes attention, embedding and head at 8 bits (the head at 6)
// and the experts at mixed 2, 3, 4 and 8 bits, as oQ's "e" variants do.
func tinyOQSpecs(c textConfig) map[string]affineSpec {
	specs := map[string]affineSpec{"model.embed": {8, 64}, "lm_head": {6, 64}}
	experts := [][2]affineSpec{{{2, 64}, {3, 64}}, {{3, 64}, {2, 64}}, {{2, 64}, {2, 64}}, {{4, 32}, {8, 64}}, {{3, 64}, {3, 64}}, {{2, 32}, {4, 64}}}
	for i := range c.NumLayers {
		pre := fmt.Sprintf("model.layers.%d.", i)
		for _, name := range []string{"in_proj", "q_proj", "k_proj", "v_proj", "o_proj"} {
			specs[pre+"attn."+name] = affineSpec{8, 64}
		}
		specs[pre+"mlp.experts.w13"] = experts[i%len(experts)][0]
		specs[pre+"mlp.experts.w2"] = experts[i%len(experts)][1]
	}
	return specs
}

func TestOQAffineMatchesDequantizedWeights(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			specs := tinyOQSpecs(c)
			quantized, dequantized := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, 2, 0.15)), specs)
			q := loadTiny(t, c, quantized)
			d := loadTiny(t, c, dequantized)

			if _, ok := q.Embed.(*nn.QuantizedEmbedding); !ok {
				t.Fatalf("embedding is %T, want a quantized embedding", q.Embed)
			}
			head, ok := q.Output.(*nn.QuantizedLinear)
			if !ok || head.Bits != 6 || head.GroupSize != 64 || head.Weight.Dim(0) != c.UnpaddedVocab {
				t.Fatalf("head = %T, want a 6-bit g64 head of %d rows", q.Output, c.UnpaddedVocab)
			}
			ids := mlx.FromValues(tinyPrompt, 1, len(tinyPrompt))
			if got, want := q.Embed.Forward(ids).AsType(mlx.DTypeFloat32).Floats(), d.Embed.Forward(ids).AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, want) {
				t.Errorf("quantized embedding rows differ from dequantized rows by %g", maxAbsDiff(got, want))
			}

			// Every split projection, head and expert bank against the dense
			// dequantized weights, on the same random activations.
			g := tensorGen{rand.New(rand.NewPCG(11, 13))}
			compare := func(what string, got, want *mlx.Array) {
				t.Helper()
				g, w := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
				// The kernels dequantize in FP32; the dense weights are rounded to BF16.
				if diff, scale := maxAbsDiff(g, w), maxAbs(w); diff > 0.01*scale+1e-3 || len(g) != len(w) {
					t.Errorf("%s: affine output differs from dequantized weights by %g (max %g)", what, diff, scale)
				}
			}
			project := func(what string, ql, dl nn.LinearLayer, in int, bits ...int) {
				t.Helper()
				want := 8
				if len(bits) != 0 {
					want = bits[0]
				}
				if p, ok := ql.(*nn.QuantizedLinear); !ok || p.Bits != want || p.GroupSize != 64 || p.Mode != "affine" {
					t.Fatalf("%s is %T, want %d-bit g64 affine", what, ql, want)
				}
				for _, tokens := range []int{3, 12} {
					x := g.normal(mlx.DTypeBFloat16, 1, 0, 1, tokens, in)
					compare(fmt.Sprintf("%s (%d tokens)", what, tokens), projectTarget(ql, x), projectTarget(dl, x))
				}
			}
			project("head", q.Output, d.Output, c.HiddenSize, 6)
			for i := range q.Layers {
				ql, dl := q.Layers[i], d.Layers[i]
				qa, da := ql.Attention, dl.Attention
				width := qa.heads * qa.headDim
				names := []string{"query", "key", "value", "relative", "gate", "sink"}
				for j, pair := range [][2]nn.LinearLayer{{qa.Query, da.Query}, {qa.Key, da.Key}, {qa.Value, da.Value}, {qa.Relative, da.Relative}, {qa.Gate, da.Gate}, {qa.Sink, da.Sink}} {
					project(fmt.Sprintf("layer %d %s", i, names[j]), pair[0], pair[1], c.HiddenSize)
				}
				project(fmt.Sprintf("layer %d output", i), qa.Output, da.Output, width)
				if qa.KeyConv.Dynamic != nil {
					project(fmt.Sprintf("layer %d key taps", i), qa.KeyConv.Dynamic, da.KeyConv.Dynamic, c.HiddenSize)
					project(fmt.Sprintf("layer %d value taps", i), qa.ValueConv.Dynamic, da.ValueConv.Dynamic, c.HiddenSize)
				}
				pre := fmt.Sprintf("model.layers.%d.mlp.experts.", i)
				indices := mlx.FromValues([]int32{0, 3, 5, 1, 7, 2, 6, 4, 2, 0}, 5, 2)
				for _, bank := range []struct {
					name   string
					q, d   expertBank
					in     int
					wanted affineSpec
				}{
					{"w13", ql.FeedForward.GateUp, dl.FeedForward.GateUp, c.HiddenSize, specs[pre+"w13"]},
					{"w2", ql.FeedForward.Down, dl.FeedForward.Down, c.ExpertWidth, specs[pre+"w2"]},
				} {
					if bank.q.Bits != bank.wanted.bits || bank.q.GroupSize != bank.wanted.groupSize || bank.q.Biases == nil || bank.d.affine() {
						t.Fatalf("layer %d %s bank: %d bits group %d, want %+v", i, bank.name, bank.q.Bits, bank.q.GroupSize, bank.wanted)
					}
					x := g.normal(mlx.DTypeBFloat16, 1, 0, 5, 1, 1, bank.in)
					compare(fmt.Sprintf("layer %d %s", i, bank.name), bank.q.project(x, indices, nil, false), bank.d.project(x, indices, nil, false))
				}
			}
		})
	})
}

// A random tiny model is chaotic: BF16-level weight changes can flip a top-k
// route, and the change grows through twelve layer visits. Routing every token
// to all experts and using smaller weights keeps the end-to-end comparison
// meaningful; the routed paths are compared per bank above.
func TestOQAffineModelMatchesDequantizedModel(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			c.TopK = c.Experts
			quantized, dequantized := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, 2, 0.08)), tinyOQSpecs(c))
			q, d := loadTiny(t, c, quantized), loadTiny(t, c, dequantized)
			for _, n := range []int{5, len(tinyPrompt)} {
				got := tinyLogits(t, q, tinyPrompt[:n], nil, 0)
				want := tinyLogits(t, d, tinyPrompt[:n], nil, 0)
				diff, scale := maxAbsDiff(got, want), maxAbs(want)
				t.Logf("%d tokens: max |diff| %g of max |logit| %g", n, diff, scale)
				if diff > 0.03*scale || scale == 0 {
					t.Fatalf("%d tokens: affine logits differ from dequantized weights by %g (max |logit| %g)", n, diff, scale)
				}
			}
		})
	})
}

func TestAffineExpertBankMatchesDequantized(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const experts, rows, width, topK = 8, 32, 128, 2
			g := tensorGen{rand.New(rand.NewPCG(3, 5))}
			x := g.normal(mlx.DTypeBFloat16, 1, 0, rows, 1, 1, width)
			indices := mlx.FromValues([]int32{
				0, 5, 1, 7, 2, 3, 4, 6, 5, 0, 7, 1, 3, 2, 6, 4,
				1, 1, 0, 2, 7, 7, 4, 3, 6, 5, 2, 0, 3, 6, 5, 4,
				0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0,
				2, 4, 6, 0, 1, 3, 5, 7, 0, 7, 1, 6, 2, 5, 3, 4,
			}, rows, topK)
			for _, spec := range []affineSpec{{2, 64}, {3, 64}, {4, 32}, {6, 64}, {8, 64}, {8, 128}} {
				dense := g.normal(mlx.DTypeBFloat16, 0.1, 0, experts, 48, width)
				w, s, b := mlx.Quantize(dense, spec.groupSize, spec.bits, "affine")
				bank := expertBank{Weight: w, BlockScales: s, Biases: b, Bits: spec.bits, GroupSize: spec.groupSize}
				reference := expertBank{Weight: mlx.Dequantize(w, s, b, spec.groupSize, spec.bits, "affine", nil).AsType(mlx.DTypeBFloat16)}
				got := bank.project(x, indices, nil, false).AsType(mlx.DTypeFloat32).Floats()
				want := reference.project(x, indices, nil, false).AsType(mlx.DTypeFloat32).Floats()
				if diff, scale := maxAbsDiff(got, want), maxAbs(want); diff > 0.01*scale {
					t.Errorf("%+v: affine expert output differs by %g (max %g)", spec, diff, scale)
				}
			}
		})
	})
}

func TestGroupedAffineExpertsPreserveRouting(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal grouped gather")
		}
		mlx.Scoped(func() {
			const rows, experts, topK, width = 128, 8, 4, 128
			random := rand.New(rand.NewPCG(23, 29))
			g := tensorGen{random}
			bank := func(outputs, in, bits int) expertBank {
				w, s, b := mlx.Quantize(g.normal(mlx.DTypeBFloat16, 0.1, 0, experts, outputs, in), 64, bits, "affine")
				return expertBank{Weight: w, BlockScales: s, Biases: b, Bits: bits, GroupSize: 64}
			}
			e := routedExperts{GateUp: bank(2*width, width, 2), Down: bank(width, width, 3), topK: topK, gateCap: 4, upCap: 25}
			indices := make([]int32, rows*topK)
			weights := make([]float32, rows*topK)
			for row := range rows {
				order := random.Perm(experts)
				for j := range topK {
					indices[row*topK+j] = int32(order[j])
					weights[row*topK+j] = float32(random.Float64())
				}
			}
			x := g.normal(mlx.DTypeBFloat16, 1, 0, rows, width)
			ids := mlx.FromValues(indices, rows, topK)
			gains := mlx.FromValues(weights, rows, topK)
			want := e.combine(x, ids, gains, false).AsType(mlx.DTypeFloat32).Floats()
			got := e.combine(x, ids, gains, true).AsType(mlx.DTypeFloat32).Floats()
			if diff, scale := maxAbsDiff(got, want), maxAbs(want); diff > 0.01*scale {
				t.Fatalf("grouping changed the affine expert result by %g (max %g)", diff, scale)
			}
		})
	})
}

func TestOQRejectsMismatchedRowSplit(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			oq := packOQ(t, c, tinyPublisherTensors(c, 4, 0.15))
			name := "model.layers.1.attn.q_proj.weight"
			oq[name] = oq[name].Slice(mlx.Slice(0, oq[name].Dim(0)-1), mlx.Slice())
			err := newTinyModel(t, c).LoadWeights(oq)
			if err == nil || !strings.Contains(err.Error(), name) || !strings.Contains(err.Error(), "rows") {
				t.Fatalf("expected a row-count error for %s, got %v", name, err)
			}
		})
	})
}

func TestOQManifestSkipsVision(t *testing.T) {
	layers := []manifest.Layer{
		{Name: "model.embed.weight"}, {Name: oqMarker}, {Name: "vision_tower.backbone.ln_pre.weight"},
	}
	oq, skipped := oqManifestLayout(layers)
	if !oq || !slices.Contains(skipped, "vision_tower.backbone.ln_pre.weight") || slices.Contains(skipped, "model.embed.weight") {
		t.Fatalf("oQ manifest: oq=%v skipped=%v", oq, skipped)
	}
	if oq, skipped := oqManifestLayout([]manifest.Layer{{Name: textPrefix + "embed.weight"}, {Name: "vision_tower.x"}}); oq || skipped != nil {
		t.Fatalf("publisher manifest: oq=%v skipped=%v", oq, skipped)
	}
}

func maxAbsDiff(a, b []float32) float32 {
	if len(a) != len(b) {
		return float32(math.Inf(1))
	}
	var m float32
	for i := range a {
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > m || d != d {
			m = d
		}
	}
	return m
}

func maxAbs(a []float32) float32 {
	var m float32
	for _, v := range a {
		m = max(m, float32(math.Abs(float64(v))))
	}
	return m
}
