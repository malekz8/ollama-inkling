package inkling2

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// Runtime LoRA adapters (OLLAMA_INKLING_LORA).
//
// An adapter is never merged into the checkpoint: the published weights keep
// their stored precision and each targeted projection gains an unmerged
// low-rank side path, y = W·x + s·B(A·x), computed in BF16. Requests opt in
// per request (api.Options.Adapter); the runner stamps the adapter on every
// batch row through Batch.Layout and salts the request's prefix-cache keys,
// so adapted and plain KV state are never shared. Rows without the adapter
// skip the side path entirely, so a request without it is bit-identical to a
// build without adapters.
//
// The adapter file is a llama.cpp LoRA GGUF (convert_lora_to_gguf.py) for
// the inkling2_loop architecture: blk.N.attn_{q,k,v,output}.weight.lora_{a,b}
// over the 24 physical layers. Looped layers share their adapter across
// visits, as they share their weights.

// loraPair is one projection's side path: x[.., in] @ A [in, r] @ B [r, out].
// The adapter's scale alpha/r is folded into B.
type loraPair struct {
	A, B *mlx.Array
}

func (p *loraPair) delta(x *mlx.Array) *mlx.Array {
	return x.AsType(mlx.DTypeBFloat16).Matmul(p.A).Matmul(p.B)
}

// attentionLoRA holds one layer's adapter for the query, key, value and
// output projections; nil pairs are not adapted. QKV concatenates the q, k
// and v A matrices for layers whose three inputs are one array.
type attentionLoRA struct {
	id                 int
	Query, Key, Value  *loraPair
	Output             *loraPair
	QKV                *mlx.Array
	queryRank, keyRank int
}

// adapterLayout is the Batch.Layout value of a row that runs an adapter.
type adapterLayout struct {
	id   int
	name string
}

// loadedAdapter is one registered adapter.
type loadedAdapter struct {
	id   int
	name string
	salt uint32
}

// rowMask reports which batch rows run adapter id: all, none, or a
// [rows, 1, 1] BF16 0/1 mask for a mix.
func rowMask(b *batch.Batch, id, rows int) (all, none bool, mask *mlx.Array) {
	if b == nil || len(b.Layout) == 0 {
		return false, true, nil
	}
	on := make([]float32, rows)
	count := 0
	for i := 0; i < rows && i < len(b.Layout); i++ {
		if l, ok := b.Layout[i].(adapterLayout); ok && l.id == id {
			on[i] = 1
			count++
		}
	}
	// A one-row layout stamps every row of a single request's forward
	// (draft verify rows share the request's layout).
	if len(b.Layout) == 1 && count == 1 {
		return true, false, nil
	}
	switch count {
	case 0:
		return false, true, nil
	case rows:
		return true, false, nil
	}
	return false, false, mlx.FromValues(on, rows, 1, 1).AsType(mlx.DTypeBFloat16)
}

func addDelta(y, d, mask *mlx.Array) *mlx.Array {
	if mask != nil {
		d = d.Multiply(mask)
	}
	return y.Add(d.AsType(y.DType()))
}

// applyInputs adds the q, k and v side paths to the projected p (p[0] query,
// p[4] key, p[6] value, as projectGrouped orders them in forward).
func (l *attentionLoRA) applyInputs(p []*mlx.Array, qIn, kIn, vIn *mlx.Array, b *batch.Batch) {
	if l == nil {
		return
	}
	_, none, mask := rowMask(b, l.id, qIn.Dim(0))
	if none {
		return
	}
	if l.QKV != nil && qIn == kIn && kIn == vIn && l.Query != nil && l.Key != nil && l.Value != nil {
		h := qIn.AsType(mlx.DTypeBFloat16).Matmul(l.QKV)
		r0, r1 := l.queryRank, l.queryRank+l.keyRank
		last := h.Dim(len(h.Dims()) - 1)
		hq := h.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, r0))
		hk := h.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(r0, r1))
		hv := h.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(r1, last))
		p[0] = addDelta(p[0], hq.Matmul(l.Query.B), mask)
		p[4] = addDelta(p[4], hk.Matmul(l.Key.B), mask)
		p[6] = addDelta(p[6], hv.Matmul(l.Value.B), mask)
		return
	}
	if l.Query != nil {
		p[0] = addDelta(p[0], l.Query.delta(qIn), mask)
	}
	if l.Key != nil {
		p[4] = addDelta(p[4], l.Key.delta(kIn), mask)
	}
	if l.Value != nil {
		p[6] = addDelta(p[6], l.Value.delta(vIn), mask)
	}
}

// applyOutput adds the output projection's side path.
func (l *attentionLoRA) applyOutput(y, x *mlx.Array, b *batch.Batch) *mlx.Array {
	if l == nil || l.Output == nil {
		return y
	}
	_, none, mask := rowMask(b, l.id, x.Dim(0))
	if none {
		return y
	}
	return addDelta(y, l.Output.delta(x), mask)
}

// AdapterLayout returns the Batch.Layout value and prefix-cache key salt for
// a request that asks for the named adapter.
func (m *targetModel) AdapterLayout(name string) (any, uint32, error) {
	for _, a := range m.adapters {
		if a.name == name {
			return adapterLayout{id: a.id, name: a.name}, a.salt, nil
		}
	}
	if len(m.adapters) == 0 {
		return nil, 0, fmt.Errorf("adapter %q requested but no adapter is loaded (set OLLAMA_INKLING_LORA)", name)
	}
	names := make([]string, len(m.adapters))
	for i, a := range m.adapters {
		names[i] = a.name
	}
	return nil, 0, fmt.Errorf("unknown adapter %q (loaded: %s)", name, strings.Join(names, ", "))
}

// adapterSalt derives a key salt with the top bit set, outside every token
// id, so salted and plain prefix-cache keys never match.
func adapterSalt(name string) uint32 {
	h := fnv.New32a()
	h.Write([]byte(name))
	return h.Sum32() | 1<<31
}

// loadLoRAFromEnv reads OLLAMA_INKLING_LORA: "name=path" (one adapter; the
// name is what requests pass as options.adapter).
func (m *targetModel) loadLoRAFromEnv() error {
	spec := strings.TrimSpace(os.Getenv("OLLAMA_INKLING_LORA"))
	if spec == "" || spec == "off" {
		return nil
	}
	name, path, ok := strings.Cut(spec, "=")
	if !ok || name == "" || path == "" {
		return fmt.Errorf("OLLAMA_INKLING_LORA=%q: want name=path", spec)
	}
	tensors, alpha, err := readLoRAGGUF(path)
	if err != nil {
		return fmt.Errorf("load Inkling2 adapter %q: %w", name, err)
	}
	return m.attachLoRA(name, tensors, alpha)
}

// loraTensor is one adapter matrix in row-major [rows, cols] F32 values.
type loraTensor struct {
	rows, cols int
	values     []float32
}

// attachLoRA installs an adapter given its GGUF-named tensors. alpha 0 means
// alpha == rank (scale 1).
func (m *targetModel) attachLoRA(name string, tensors map[string]loraTensor, alpha float32) error {
	if len(m.adapters) > 0 {
		return fmt.Errorf("only one adapter is supported, %q is already loaded", m.adapters[0].name)
	}
	id := len(m.adapters) + 1
	used := 0
	hidden := m.config.HiddenSize
	for i := range m.Layers {
		a := &m.Layers[i].Attention
		l := &attentionLoRA{id: id}
		targets := []struct {
			gguf    string
			dst     **loraPair
			in, out int
		}{
			{"attn_q", &l.Query, hidden, a.heads * a.headDim},
			{"attn_k", &l.Key, hidden, a.kvHeads * a.headDim},
			{"attn_v", &l.Value, hidden, a.kvHeads * a.headDim},
			{"attn_output", &l.Output, a.heads * a.headDim, hidden},
		}
		any := false
		for _, tg := range targets {
			base := fmt.Sprintf("blk.%d.%s.weight.lora_", i, tg.gguf)
			ta, okA := tensors[base+"a"]
			tb, okB := tensors[base+"b"]
			if !okA && !okB {
				continue
			}
			if okA != okB {
				return fmt.Errorf("%s: lora_a and lora_b must both be present", base)
			}
			// llama.cpp stores A as [r, in] and B as [out, r] (row-major).
			rank := ta.rows
			if ta.cols != tg.in || tb.rows != tg.out || tb.cols != rank {
				return fmt.Errorf("%s: adapter shapes A[%d,%d] B[%d,%d] do not fit projection in %d out %d",
					base, ta.rows, ta.cols, tb.rows, tb.cols, tg.in, tg.out)
			}
			scale := float32(1)
			if alpha > 0 {
				scale = alpha / float32(rank)
			}
			// Built in a function scope so only the BF16 results stay resident.
			ab := mlx.ScopedEval(func() []*mlx.Array {
				A := mlx.FromValues(ta.values, ta.rows, ta.cols).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
				B := mlx.MulScalar(mlx.FromValues(tb.values, tb.rows, tb.cols), scale).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
				return []*mlx.Array{mlx.Contiguous(A, false), mlx.Contiguous(B, false)}
			})
			*tg.dst = &loraPair{A: ab[0], B: ab[1]}
			used += 2
			any = true
		}
		if !any {
			continue
		}
		if l.Query != nil && l.Key != nil && l.Value != nil {
			l.queryRank, l.keyRank = l.Query.A.Dim(1), l.Key.A.Dim(1)
			l.QKV = mlx.ScopedEval(func() []*mlx.Array {
				return []*mlx.Array{mlx.Contiguous(mlx.Concatenate([]*mlx.Array{l.Query.A, l.Key.A, l.Value.A}, 1), false)}
			})[0]
		}
		a.LoRA = l
	}
	if used != len(tensors) {
		return fmt.Errorf("adapter has %d tensors, %d match Inkling2 attention projections", len(tensors), used)
	}
	m.adapters = append(m.adapters, loadedAdapter{id: id, name: name, salt: adapterSalt(name)})
	return nil
}

// readLoRAGGUF reads the F16/F32 LoRA tensors of a llama.cpp adapter GGUF and
// its adapter.lora.alpha.
func readLoRAGGUF(path string) (map[string]loraTensor, float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	r := &ggufReader{r: f}
	if magic := r.bytes(4); string(magic) != "GGUF" {
		return nil, 0, fmt.Errorf("%s is not a GGUF file", path)
	}
	version := r.u32()
	if version < 2 {
		return nil, 0, fmt.Errorf("GGUF version %d is not supported", version)
	}
	count, kvs := r.u64(), r.u64()
	alpha, alignment := float32(0), uint64(32)
	arch, kind := "", ""
	for range kvs {
		key := r.str()
		typ := r.u32()
		v := r.value(typ)
		switch key {
		case "adapter.lora.alpha":
			if x, ok := v.(float64); ok {
				alpha = float32(x)
			}
		case "general.alignment":
			if x, ok := v.(uint64); ok && x > 0 {
				alignment = x
			}
		case "general.architecture":
			arch, _ = v.(string)
		case "adapter.type":
			kind, _ = v.(string)
		}
	}
	if r.err != nil {
		return nil, 0, r.err
	}
	if arch != "inkling2_loop" || kind != "lora" {
		return nil, 0, fmt.Errorf("%s: want an inkling2_loop LoRA adapter, got architecture %q type %q", path, arch, kind)
	}
	type info struct {
		name   string
		dims   []uint64
		typ    uint32
		offset uint64
	}
	infos := make([]info, count)
	for i := range infos {
		infos[i].name = r.str()
		nd := r.u32()
		infos[i].dims = make([]uint64, nd)
		for d := range infos[i].dims {
			infos[i].dims[d] = r.u64()
		}
		infos[i].typ = r.u32()
		infos[i].offset = r.u64()
	}
	if r.err != nil {
		return nil, 0, r.err
	}
	start := (r.pos + alignment - 1) / alignment * alignment
	out := make(map[string]loraTensor, count)
	for _, t := range infos {
		if len(t.dims) != 2 {
			return nil, 0, fmt.Errorf("%s: tensor %s has %d dims, want 2", path, t.name, len(t.dims))
		}
		// GGUF lists the fastest-varying dimension first.
		cols, rows := int(t.dims[0]), int(t.dims[1])
		n := rows * cols
		var size int
		switch t.typ {
		case 0:
			size = 4
		case 1:
			size = 2
		default:
			return nil, 0, fmt.Errorf("%s: tensor %s has GGML type %d, want F16 or F32", path, t.name, t.typ)
		}
		buf := make([]byte, n*size)
		if _, err := f.ReadAt(buf, int64(start+t.offset)); err != nil {
			return nil, 0, fmt.Errorf("%s: read %s: %w", path, t.name, err)
		}
		values := make([]float32, n)
		for i := range values {
			if size == 4 {
				values[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
			} else {
				values[i] = halfToFloat(binary.LittleEndian.Uint16(buf[2*i:]))
			}
		}
		out[t.name] = loraTensor{rows: rows, cols: cols, values: values}
	}
	return out, alpha, nil
}

type ggufReader struct {
	r   io.Reader
	pos uint64
	err error
}

func (g *ggufReader) bytes(n int) []byte {
	if g.err != nil {
		return make([]byte, n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(g.r, b); err != nil {
		g.err = err
	}
	g.pos += uint64(n)
	return b
}

func (g *ggufReader) u32() uint32 { return binary.LittleEndian.Uint32(g.bytes(4)) }
func (g *ggufReader) u64() uint64 { return binary.LittleEndian.Uint64(g.bytes(8)) }
func (g *ggufReader) str() string {
	n := g.u64()
	if n > 1<<20 {
		g.err = fmt.Errorf("GGUF string of %d bytes", n)
		return ""
	}
	return string(g.bytes(int(n)))
}

// value reads one GGUF metadata value; numbers come back as uint64, int64 or
// float64, arrays are skipped.
func (g *ggufReader) value(typ uint32) any {
	switch typ {
	case 0, 7: // uint8, bool
		return uint64(g.bytes(1)[0])
	case 1:
		return int64(int8(g.bytes(1)[0]))
	case 2:
		return uint64(binary.LittleEndian.Uint16(g.bytes(2)))
	case 3:
		return int64(int16(binary.LittleEndian.Uint16(g.bytes(2))))
	case 4:
		return uint64(g.u32())
	case 5:
		return int64(int32(g.u32()))
	case 6:
		return float64(math.Float32frombits(g.u32()))
	case 8:
		return g.str()
	case 9:
		et, n := g.u32(), g.u64()
		for range n {
			g.value(et)
			if g.err != nil {
				break
			}
		}
		return nil
	case 10:
		return g.u64()
	case 11:
		return int64(g.u64())
	case 12:
		return math.Float64frombits(g.u64())
	}
	g.err = fmt.Errorf("unknown GGUF value type %d", typ)
	return nil
}

func halfToFloat(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		// Subnormal: normalize.
		e := int32(-14)
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x3ff
		return math.Float32frombits(sign | uint32(e+127)<<23 | mant<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}
