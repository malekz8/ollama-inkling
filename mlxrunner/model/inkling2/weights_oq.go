package inkling2

import (
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// oMLX's oQ converter (omlx/patches/inkling2/oq_layout.py) renames the
// publisher checkpoint, stacks the attention projections that share an input,
// moves the residual and loop queries onto their layers and widens the loop
// controllers to FP32. Every step is a concatenation, reshape, transpose or
// exact cast, so this reader undoes them into the publisher structures. oQ then
// quantizes the projections and experts with MLX affine quantization; each
// tensor's bits and group size follow from its shapes and input width.
const (
	oqPrefix       = "model."
	oqVisionPrefix = "vision_tower."
	oqMarker       = oqPrefix + "layers.0.mlp.router_weight"
)

func isOQLayout(tensors map[string]*mlx.Array) bool {
	return tensors[textPrefix+"embed.weight"] == nil && tensors[oqMarker] != nil
}

// oqManifestLayout reports whether a manifest holds the oQ layout and which of
// its tensors to leave unloaded. oQ loads are text only, so the vision tower
// (including any quantization companions) is never materialized.
func oqManifestLayout(layers []manifest.Layer) (oq bool, skipped []string) {
	var vision []string
	for _, layer := range layers {
		switch {
		case layer.Name == oqMarker:
			oq = true
		case strings.HasPrefix(layer.Name, oqVisionPrefix):
			vision = append(vision, layer.Name, layer.Name+".scale", layer.Name+".bias")
		}
	}
	if !oq {
		return false, nil
	}
	return true, vision
}

func (m *targetModel) loadOQWeights(tensors map[string]*mlx.Array) error {
	// With the SSD expert cache the expert banks stay in the blob files and
	// the cache fills slot banks instead.
	weightOnly, err := nvfp4WeightOnly()
	if err != nil {
		return err
	}
	r := weightReader{tensors: tensors, skipExperts: m.experts != nil, nvfp4WeightOnly: weightOnly}
	c := m.config
	var embedding oqMatrix
	if m.ssdEmbed == nil {
		embedding = r.oqMatrix(oqPrefix+"embed", c.HiddenSize, c.VocabSize)
	}
	head := r.oqMatrix("lm_head", c.HiddenSize, c.VocabSize)
	m.EmbedNorm = r.tensor(oqPrefix+"embed_norm.weight", c.HiddenSize)
	m.OutputNorm = r.tensor(oqPrefix+"norm.weight", c.HiddenSize)
	m.OutputQuery = r.oqQuery(oqPrefix+"final_input.query", 1, c.HiddenSize)
	if r.err != nil {
		return r.err
	}
	if m.ssdEmbed != nil {
		m.Embed = m.ssdEmbed
	} else if embedding.bits == 0 {
		m.Embed = nn.NewEmbedding(embedding.weight)
	} else {
		m.Embed = &nn.QuantizedEmbedding{
			Weight: embedding.weight, Scales: embedding.scales, QBiases: embedding.biases,
			GroupSize: embedding.groupSize, Bits: embedding.bits, Mode: "affine",
		}
	}
	if head.bits == 0 {
		m.setDenseOutput(head.weight)
	} else {
		// The FP32 and compact BF16 heads apply only to the publisher's BF16 head.
		m.fp32Output = false
		m.Output = head.rows(0, c.UnpaddedVocab).linear()
	}

	m.Layers = make([]decoderLayer, c.NumLayers)
	for _, visit := range m.plan {
		if visit.pass == 0 {
			m.Layers[visit.layer] = r.oqLayer(c, visit.layer, visit.local)
		}
	}
	if r.err != nil || m.experts == nil {
		return r.err
	}
	return m.experts.attach(m)
}

// oqMatrix is one stored projection, optionally with leading expert
// dimensions: a dense weight, or affine codes with a BF16 scale and bias per
// group of input columns.
type oqMatrix struct {
	weight, scales, biases *mlx.Array
	bits, groupSize        int
}

var oqAffineBits = []int{2, 3, 4, 5, 6, 8}

// oqMatrix reads base+".weight" with shape [outer..., in]. The manifest loader
// stores an affine weight's companions as ".weight_scale" and ".weight_qbias".
func (r *weightReader) oqMatrix(base string, in int, outer ...int) oqMatrix {
	if r.err != nil {
		return oqMatrix{}
	}
	name := base + ".weight"
	weight, scales := r.tensors[name], r.tensors[name+"_scale"]
	if weight == nil || scales == nil {
		return oqMatrix{weight: r.tensor(name, slices.Concat(outer, []int{in})...)}
	}
	biases := r.tensors[name+"_qbias"]
	dims, scaleDims := weight.Dims(), scales.Dims()
	switch {
	case biases == nil:
		r.err = fmt.Errorf("Inkling2 tensor %q has scales but no affine biases", name)
	case weight.DType() != mlx.DTypeUint32:
		r.err = fmt.Errorf("Inkling2 quantized tensor %q has dtype %v, want uint32", name, weight.DType())
	case len(dims) != len(outer)+1 || !slices.Equal(dims[:len(outer)], outer):
		r.err = fmt.Errorf("Inkling2 quantized tensor %q has shape %v, want %v x packed columns", name, dims, outer)
	case len(scaleDims) != len(dims) || scaleDims[len(dims)-1] <= 0 || in%scaleDims[len(dims)-1] != 0 || dims[len(dims)-1]*32%in != 0:
		r.err = fmt.Errorf("Inkling2 quantized tensor %q shapes %v and scales %v do not pack %d input columns", name, dims, scaleDims, in)
	}
	if r.err != nil {
		return oqMatrix{}
	}
	groups := scaleDims[len(dims)-1]
	result := oqMatrix{weight: weight, scales: scales, biases: biases, bits: dims[len(dims)-1] * 32 / in, groupSize: in / groups}
	if !slices.Contains(oqAffineBits, result.bits) || !slices.Contains([]int{32, 64, 128}, result.groupSize) {
		r.err = fmt.Errorf("Inkling2 quantized tensor %q has unsupported affine %d-bit group size %d", name, result.bits, result.groupSize)
		return oqMatrix{}
	}
	groupShape := slices.Concat(outer, []int{groups})
	r.tensor(name+"_scale", groupShape...)
	r.tensor(name+"_qbias", groupShape...)
	return result
}

// rows selects output rows of a matrix. Affine groups run along the input
// axis, so a row range of the codes, scales and biases is an exact split.
func (q oqMatrix) rows(start, end int) oqMatrix {
	pick := func(x *mlx.Array) *mlx.Array {
		if x == nil {
			return nil
		}
		return x.Slice(mlx.Slice(start, end), mlx.Slice())
	}
	return oqMatrix{weight: pick(q.weight), scales: pick(q.scales), biases: pick(q.biases), bits: q.bits, groupSize: q.groupSize}
}

func (q oqMatrix) linear() nn.LinearLayer {
	if q.bits == 0 {
		return nn.NewLinear(q.weight, nil)
	}
	return &nn.QuantizedLinear{
		Weight: q.weight, Scales: q.scales, QBiases: q.biases,
		GroupSize: q.groupSize, Bits: q.bits, Mode: "affine",
	}
}

// oqSplit reads a row concatenation of projections that share an input and
// returns one linear layer per part. The parts must cover the stored rows.
func (r *weightReader) oqSplit(base string, in int, parts []string, widths []int) []nn.LinearLayer {
	layers := make([]nn.LinearLayer, len(widths))
	total := 0
	for _, width := range widths {
		total += width
	}
	if r.err == nil {
		if weight := r.tensors[base+".weight"]; weight != nil && weight.NumDims() == 2 && weight.Dim(0) != total {
			r.err = fmt.Errorf("Inkling2 tensor %q has %d rows, want %d from the config (%s = %v)",
				base+".weight", weight.Dim(0), total, strings.Join(parts, " + "), widths)
		}
	}
	matrix := r.oqMatrix(base, in, total)
	if r.err != nil {
		return layers
	}
	start := 0
	for i, width := range widths {
		layers[i] = matrix.rows(start, start+width).linear()
		start += width
	}
	return layers
}

// oqQuery reads a [rows, H] query table. A single row is a vector.
func (r *weightReader) oqQuery(name string, rows, width int) *mlx.Array {
	query := r.tensor(name, rows, width)
	if r.err != nil || rows != 1 {
		return query
	}
	return query.Reshape(width)
}

// oqConv reads a fixed [channels, taps] convolution as the [taps, channels]
// chronological weight the forward pass uses.
func (r *weightReader) oqConv(name string, channels, taps int) shortConv {
	weight := r.tensor(name, channels, taps)
	if r.err != nil {
		return shortConv{}
	}
	return shortConv{Weight: weight.Transpose(1, 0)}
}

func (r *weightReader) oqExperts(base string, experts, rows, cols int) expertBank {
	if r.skipExperts {
		return expertBank{}
	}
	if global := r.tensors[base+".global_scale"]; global != nil {
		return r.oqNVFP4Experts(base, experts, rows, cols)
	}
	m := r.oqMatrix(base, cols, experts, rows)
	if m.bits == 0 {
		return expertBank{Weight: m.weight}
	}
	return expertBank{Weight: m.weight, BlockScales: m.scales, Biases: m.biases, Bits: m.bits, GroupSize: m.groupSize}
}

func (r *weightReader) oqLayer(c textConfig, index int, local bool) decoderLayer {
	prefix := fmt.Sprintf("%slayers.%d.", oqPrefix, index)
	layer := decoderLayer{
		Attention:         r.oqAttention(c, prefix, local),
		AttentionOutput:   r.oqConv(prefix+"attn_conv", c.HiddenSize, c.ConvTaps),
		FeedForwardNorm:   r.tensor(prefix+"mlp_norm.weight", c.HiddenSize),
		FeedForwardQuery:  r.oqQuery(prefix+"mlp_input.query", 1, c.HiddenSize),
		FeedForwardOutput: r.oqConv(prefix+"mlp_conv", c.HiddenSize, c.ConvTaps),
		FeedForward: routedExperts{
			// oQ widens the router to FP32; the forward pass computes it in FP32.
			Router:     r.tensor(prefix+"mlp.router_weight", c.Experts, c.HiddenSize),
			GateUp:     r.oqExperts(prefix+"mlp.experts.w13", c.Experts, 2*c.ExpertWidth, c.HiddenSize),
			Down:       r.oqExperts(prefix+"mlp.experts.w2", c.Experts, c.HiddenSize, c.ExpertWidth),
			topK:       c.TopK,
			routeScale: c.RouteScale,
			gateCap:    c.GateCap,
			upCap:      c.UpCap,
		},
	}
	if c.GateBias {
		layer.FeedForward.Bias = r.tensor(prefix+"mlp.router_bias", c.Experts)
	}
	if local {
		norm := r.tensor(prefix+"attn_norm.weight", c.HiddenSize)
		layer.AttentionNorm = []*mlx.Array{norm, norm, norm}
	} else {
		layer.AttentionNorm = make([]*mlx.Array, 3)
		for i, projection := range []string{"q", "k", "v"} {
			layer.AttentionNorm[i] = r.tensor(prefix+projection+"_input_norm.weight", c.HiddenSize)
		}
	}
	if index > 0 {
		// The publisher's attn_queries[i-1]: one query for a local layer, one
		// per q/k/v input for a global layer.
		rows := 3
		if local {
			rows = 1
		}
		layer.AttentionQuery = r.oqQuery(prefix+"attn_input.query", rows, c.HiddenSize)
	}
	if c.Loop != nil && index >= c.Loop.Start && index < c.Loop.End {
		rank, width := c.Loop.GateRank, c.HiddenSize
		inputs := len(loopInputs)
		// Rows [q[2i], kv[2i], kv[2i+1], q[2i+1]] of the publisher's cross-pass
		// tables: the order of the attn, k, v and mlp message inputs.
		queries := r.tensor(prefix+"loop_message.query", inputs, width)
		down := r.tensor(prefix+"loop_down", inputs, 2, width, rank)
		gainForget := r.tensor(prefix+"loop_gain_forget", inputs, rank, 2*width)
		if r.err == nil {
			layer.MessageQueries = queries
			layer.MessageProjections = make([]messageGate, inputs)
			for i := range inputs {
				// down [2, H, rank] holds the input and message halves of the
				// publisher's [rank, 2H] down projection, transposed.
				d := down.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice()).Reshape(2, width, rank)
				// oQ widened the BF16 down projection to FP32. Restore its dtype so
				// the projection rounds as the publisher's does.
				d = d.Transpose(2, 0, 1).Reshape(rank, 2*width).AsType(mlx.DTypeBFloat16)
				// gain_forget [rank, 2H] = [gain^T, forget^T].
				g := gainForget.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()).Reshape(rank, 2*width)
				gain := g.Slice(mlx.Slice(), mlx.Slice(0, width)).Transpose(1, 0)
				forget := g.Slice(mlx.Slice(), mlx.Slice(width, 2*width)).Transpose(1, 0)
				layer.MessageProjections[i] = newMessageGate(c, d, gain, forget)
			}
		}
	}
	return layer
}

func (r *weightReader) oqAttention(c textConfig, prefix string, local bool) selfAttention {
	dim, heads, kvHeads := c.HeadDim, c.Heads, c.KVHeads
	relativeRange, window := c.RelativeRange, 0
	if local {
		dim, heads, kvHeads = c.LocalHeadDim, c.LocalHeads, c.LocalKVHeads
		relativeRange, window = c.Window, c.Window
	}
	width, kvWidth, relWidth := dim*heads, dim*kvHeads, heads*c.RelativeDim
	a := selfAttention{
		Output:             r.oqMatrix(prefix+"attn.o_proj", width, c.HiddenSize).linear(),
		PositionProjection: r.tensor(prefix+"attn.rel_proj", c.RelativeDim, relativeRange),
		QueryScale:         r.tensor(prefix+"attn.q_scale", heads, dim),
		RelativeScale:      r.tensor(prefix+"attn.r_scale", heads, c.RelativeDim),
		headDim:            dim, heads: heads, kvHeads: kvHeads, window: window,
		rmsEpsilon: c.NormEps, qkClip: c.QKClip, relativeClip: c.RelativeClip,
		logFloor: c.LogFloor, logAlpha: c.LogAlpha,
	}
	if local {
		p := r.oqSplit(prefix+"attn.in_proj", c.HiddenSize,
			[]string{"wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"},
			[]int{width, kvWidth, kvWidth, relWidth, width, heads})
		a.Query, a.Key, a.Value, a.Relative, a.Gate, a.Sink = p[0], p[1], p[2], p[3], p[4], p[5]
		a.KeyConv = r.oqConv(prefix+"attn.k_conv", kvWidth, c.ConvTaps)
		a.ValueConv = r.oqConv(prefix+"attn.v_conv", kvWidth, c.ConvTaps)
		return a
	}
	q := r.oqSplit(prefix+"attn.q_proj", c.HiddenSize,
		[]string{"wq_du", "wr_du", "gate_attn", "attn_sink_proj"}, []int{width, relWidth, width, heads})
	a.Query, a.Relative, a.Gate, a.Sink = q[0], q[1], q[2], q[3]
	convWidth := kvHeads * c.ConvTaps
	k := r.oqSplit(prefix+"attn.k_proj", c.HiddenSize, []string{"wk_dv", "k_sconv.weight_proj"}, []int{kvWidth, convWidth})
	v := r.oqSplit(prefix+"attn.v_proj", c.HiddenSize, []string{"wv_dv", "v_sconv.weight_proj"}, []int{kvWidth, convWidth})
	a.Key, a.Value = k[0], v[0]
	a.KeyConv = shortConv{Weight: r.tensor(prefix+"attn.k_static", c.ConvTaps, kvWidth), Dynamic: k[1], heads: kvHeads}
	a.ValueConv = shortConv{Weight: r.tensor(prefix+"attn.v_static", c.ConvTaps, kvWidth), Dynamic: v[1], heads: kvHeads}
	return a
}

// oqNVFP4Experts reads a bank kept in the publisher's NVFP4 codes (oQ4e):
// U32 words of eight E2M1 values, a U8 (E4M3) scale per 16 input columns and
// a per-expert global scale; there are no affine biases.
func (r *weightReader) oqNVFP4Experts(base string, experts, rows, cols int) expertBank {
	name := base + ".weight"
	if r.err == nil && cols%16 != 0 {
		r.err = fmt.Errorf("Inkling2 NVFP4 bank %q has %d input columns, want a multiple of 16", name, cols)
	}
	weight := r.tensor(name, experts, rows, cols/8)
	scales := r.tensor(name+"_scale", experts, rows, cols/16)
	global := r.tensor(base+".global_scale", experts)
	if r.err == nil {
		switch {
		case weight.DType() != mlx.DTypeUint32:
			r.err = fmt.Errorf("Inkling2 NVFP4 bank %q has dtype %v, want uint32", name, weight.DType())
		case scales.DType() != mlx.DTypeUint8:
			r.err = fmt.Errorf("Inkling2 NVFP4 bank %q scales have dtype %v, want uint8", name, scales.DType())
		}
	}
	if r.err != nil {
		return expertBank{}
	}
	return expertBank{
		Weight: weight, BlockScales: scales,
		Maxima: global.AsType(mlx.DTypeFloat32), Denominator: oqNVFP4DenominatorArray(),
		WeightOnly: r.nvfp4WeightOnly,
	}
}
