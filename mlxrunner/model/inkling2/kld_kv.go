package inkling2

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// KVSetting is a KV cache setting for the global layers in the KLD tool:
// bf16 (Tiers nil) or age-tiered.
type KVSetting struct {
	Tiers *cache.TierConfig
	// Pin selects the chat roles kept bf16 in tiered caches (kv_pins.go).
	Pin KVPin
}

func (s KVSetting) String() string {
	if s.Tiers == nil {
		return "bf16"
	}
	c := s.Tiers
	out := fmt.Sprintf("tiered:r%d:q8@%d:q4@%d:f%d:b%d:g%d", c.Recent, c.Q8, c.Q4, c.FloorBits, c.Block, c.GroupSize)
	if s.Pin.Enabled() {
		out += ":pin=" + s.Pin.String()
	}
	return out
}

// apply switches the model's new caches to the setting.
func (s KVSetting) apply(m *targetModel) error {
	if err := m.SetKVTiers(s.Tiers); err != nil {
		return err
	}
	m.SetKVPin(s.Pin)
	return nil
}

// ParseKVSetting reads "bf16" or "tiered"; tiered takes the settings in
// base (the environment's or the defaults) with the overrides applied.
func ParseKVSetting(spec string, base cache.TierConfig) (KVSetting, error) {
	switch strings.ToLower(strings.TrimSpace(spec)) {
	case "bf16":
		return KVSetting{}, nil
	case "tiered":
		if err := base.Validate(0); err != nil {
			return KVSetting{}, err
		}
		return KVSetting{Tiers: &base}, nil
	}
	return KVSetting{}, fmt.Errorf("kv setting %q: want bf16 or tiered", spec)
}

// KVTiersFromEnv returns the tier settings of OLLAMA_INKLING_KV_* (defaults
// for unset values), whatever OLLAMA_INKLING_KV says.
func KVTiersFromEnv() (cache.TierConfig, error) { return kvTierSettings() }

// KVBytesFor estimates the attention and convolution caches for ctx tokens
// with the global layers at setting s (bf16 or tiered, see TierCounts).
func (t *TeacherForced) KVBytesFor(ctx int, s KVSetting) int64 {
	c := t.m.config
	var n int64
	for _, visit := range t.m.plan {
		local := slices.Contains(c.LocalLayers, visit.layer)
		width := c.KVHeads * c.HeadDim
		switch {
		case local:
			n += int64(2 * 2 * min(ctx, c.Window) * c.LocalKVHeads * c.LocalHeadDim)
			width = c.LocalKVHeads * c.LocalHeadDim
		case s.Tiers != nil:
			for bits, count := range s.Tiers.TierCounts(ctx) {
				n += int64(count) * s.Tiers.TokenBytes(bits, c.KVHeads, c.HeadDim)
			}
			n += int64(256) * s.Tiers.TokenBytes(16, c.KVHeads, c.HeadDim) // tail capacity
			if s.Pin.Enabled() {
				// Worst case: the pin budget (or every token) held bf16.
				pinned := ctx
				if s.Pin.Max > 0 {
					pinned = min(ctx, s.Pin.Max)
				}
				n += int64(pinned) * (s.Tiers.TokenBytes(16, c.KVHeads, c.HeadDim) - s.Tiers.TokenBytes(s.Tiers.FloorBits, c.KVHeads, c.HeadDim))
			}
		default:
			n += int64(2 * 2 * ctx * width)
		}
		n += int64(2 * (c.ConvTaps - 1) * (2*width + 2*c.HiddenSize))
	}
	return n
}

// AttentionScratchBytes bounds the transient attention buffers of one global
// visit at ctx tokens: the bf16 history (dequantized tiers joined with the
// tail) and its float32 copy, plus the dense relative bias, scores and mask
// of a prefill chunk (budget, see prefillChunk).
func (t *TeacherForced) AttentionScratchBytes(ctx int, chunkBudget int64) int64 {
	c := t.m.config
	return int64(ctx)*int64(2*c.KVHeads*c.HeadDim)*(2+4) + chunkBudget
}

// prefillChunk is the prefill forward width at offset: the fixed chunk, or
// (auto) the largest power of two from 2048 down to 64 whose dense attention
// buffers (bias, scores, mask: about 3 x heads x chunk x keys float32 on
// devices without the fused relative prefill kernel) fit the budget.
func (o TeacherForcedOptions) prefillChunk(offset, heads int) int {
	if o.PrefillChunk > 0 {
		return o.PrefillChunk
	}
	budget := o.ChunkScratchBytes
	if budget <= 0 {
		budget = DefaultChunkScratchBytes
	}
	return prefillChunkFor(offset, heads, budget)
}

// DefaultChunkScratchBytes is the auto prefill chunk's attention budget.
const DefaultChunkScratchBytes int64 = 512 << 20

// PrefillPlan lists the prefill chunks of one window prefix of n tokens.
func (o TeacherForcedOptions) PrefillPlan(n, heads int) []int {
	var ends []int
	for p := 0; p < n; {
		p = min(n, p+o.prefillChunk(p, heads))
		ends = append(ends, p)
	}
	return ends
}

// prefillWindow runs ids[from:to] through the model in planned chunks,
// evaluating the caches after each, and returns the hidden state of the last
// row, held by keep.
func (t *TeacherForced) prefillWindow(o TeacherForcedOptions, states []cache.Cache, ids []int32, from, to int, keep *mlx.Scope) *mlx.Array {
	layers := cache.Layers(states)
	var last *mlx.Array
	for p := from; p < to; {
		end := min(to, p+o.prefillChunk(p, t.m.config.Heads))
		mlx.Scoped(func() {
			outs := mlx.ScopedArrays(func() []*mlx.Array {
				b := &batch.Batch{
					InputIDs:   mlx.FromValues(ids[p:end], 1, end-p),
					SeqOffsets: []int32{int32(p)}, SeqQueryLens: []int32{int32(end - p)},
				}
				hidden, _ := t.m.Forward(b, layers)
				row := hidden.Slice(mlx.Slice(), mlx.Slice(end-p-1, end-p), mlx.Slice())
				out := []*mlx.Array{mlx.Contiguous(row, false)}
				for _, s := range states {
					out = append(out, s.State()...)
				}
				return out
			})
			mlx.Eval(outs...)
			if last != nil {
				keep.Discard(last)
			}
			last = outs[0]
			keep.Attach(last)
		})
		p = end
	}
	return last
}

// kvUsage is the global caches' size per precision at the end of a window.
type kvUsage map[int]cache.TierUsage

func (u kvUsage) total() int64 {
	var n int64
	for _, x := range u {
		n += x.Bytes
	}
	return n
}

// globalKVUsage measures the global visits' caches: tiered caches per tier,
// bf16 KVCaches as bf16 (allocated buffer).
func (t *TeacherForced) globalKVUsage(states []cache.Cache) kvUsage {
	u := kvUsage(KVTierUsage(states))
	for i, s := range states {
		if i%numVisitCaches != 0 {
			continue
		}
		if kv, ok := s.(*cache.KVCache); ok {
			x := u[16]
			x.Tokens += kv.Offset()
			x.Bytes += int64(cache.CopyBytes(kv))
			u[16] = x
		}
	}
	return u
}

// KVTierResult reports one precision's share of the global KV caches.
type KVTierResult struct {
	Bits   int     `json:"bits"`
	Tokens int     `json:"tokens"`
	MB     float64 `json:"mb"`
}

func (u kvUsage) results() []KVTierResult {
	var out []KVTierResult
	for _, bits := range []int{16, 8, 6, 5, 4, 3, 2} {
		if x, ok := u[bits]; ok {
			out = append(out, KVTierResult{Bits: bits, Tokens: x.Tokens, MB: float64(x.Bytes) / 1e6})
		}
	}
	return out
}

// BucketResult summarizes the scored positions in [From, To) of their
// windows (To -1: no end).
type BucketResult struct {
	From      int     `json:"from"`
	To        int     `json:"to"`
	Positions int     `json:"positions"`
	KLDMean   float64 `json:"kld_mean"`
	Top1Agree float64 `json:"top1_agree"`
	NLLExact  float64 `json:"nll_exact_mean"`
	NLLDelta  float64 `json:"nll_delta_mean"`
	PPLChange float64 `json:"ppl_change"`
	// MsPerToken is the mean forward time of the bucket's scored positions
	// (verify forwards split evenly over their rows).
	MsPerToken float64 `json:"ms_per_token,omitempty"`
}

type bucketAcc struct {
	bounds []int
	n      []int
	scored []int
	kld    []float64
	agree  []int
	nll    []float64
	delta  []float64
	ms     []float64
}

func newBucketAcc(bounds []int) *bucketAcc {
	k := len(bounds) + 1
	return &bucketAcc{bounds: bounds, n: make([]int, k), scored: make([]int, k), kld: make([]float64, k),
		agree: make([]int, k), nll: make([]float64, k), delta: make([]float64, k), ms: make([]float64, k)}
}

func (a *bucketAcc) index(pos int) int {
	i, _ := slices.BinarySearch(a.bounds, pos+1)
	return i
}

func (a *bucketAcc) add(pos int, kld float64, agree bool, scored bool, nll, delta, ms float64) {
	i := a.index(pos)
	a.n[i]++
	a.ms[i] += ms
	a.kld[i] += kld
	if agree {
		a.agree[i]++
	}
	if scored {
		a.scored[i]++
		a.nll[i] += nll
		a.delta[i] += delta
	}
}

func (a *bucketAcc) results() []BucketResult {
	var out []BucketResult
	for i := range a.n {
		if a.n[i] == 0 {
			continue
		}
		b := BucketResult{From: 0, To: -1, Positions: a.n[i], KLDMean: a.kld[i] / float64(a.n[i]),
			Top1Agree: float64(a.agree[i]) / float64(a.n[i]), MsPerToken: a.ms[i] / float64(a.n[i])}
		if i > 0 {
			b.From = a.bounds[i-1]
		}
		if i < len(a.bounds) {
			b.To = a.bounds[i]
		}
		if a.scored[i] > 0 {
			b.NLLExact, b.NLLDelta = a.nll[i]/float64(a.scored[i]), a.delta[i]/float64(a.scored[i])
			b.PPLChange = math.Exp(b.NLLDelta) - 1
		}
		out = append(out, b)
	}
	return out
}

// GenerateOptions configures greedy generation through the engine (no
// server): the first segment is prefilled, then after each later segment
// (prefilled too) the model decodes greedily until a token containing a
// newline, an end token or MaxTokens. Generated tokens stay in the context.
type GenerateOptions struct {
	Segments  [][]int32
	MaxTokens int
	KV        KVSetting
	// PrefillChunk, ChunkScratchBytes: as in TeacherForcedOptions.
	PrefillChunk      int
	ChunkScratchBytes int64
	Progress          func(format string, args ...any)
}

// GenerateResult is one segment's answer.
type GenerateResult struct {
	Text      string  `json:"text"`
	Tokens    []int32 `json:"tokens"`
	Offset    int     `json:"offset"`
	MsPerTok  float64 `json:"ms_per_token"`
	PrefillMs float64 `json:"prefill_ms"`
}

// Generate runs the segments with exact expert routing and returns one
// answer per segment after the first, plus the global KV usage at the end.
func (t *TeacherForced) Generate(o GenerateOptions) ([]GenerateResult, []KVTierResult, error) {
	if len(o.Segments) < 2 {
		return nil, nil, errors.New("generate: want a context segment and at least one question")
	}
	if o.MaxTokens <= 0 {
		o.MaxTokens = 24
	}
	if err := t.m.SetExpertPolicy(ExpertPolicy{mode: expertModeExact}); err != nil {
		return nil, nil, err
	}
	loaded, loadedPin := t.m.kvTiers, t.m.kvPin
	defer func() { t.m.kvTiers, t.m.kvPin = loaded, loadedPin }()
	if err := o.KV.apply(t.m); err != nil {
		return nil, nil, err
	}
	opts := TeacherForcedOptions{PrefillChunk: o.PrefillChunk, ChunkScratchBytes: o.ChunkScratchBytes}
	states := t.m.NewCaches()
	defer func() {
		for _, s := range states {
			s.Free()
		}
	}()
	vocab := t.m.config.UnpaddedVocab
	greedy := func(hidden *mlx.Array) int32 {
		var id int32
		mlx.Scoped(func() {
			logits := t.m.Unembed(hidden).AsType(mlx.DTypeFloat32).Reshape(-1)
			if logits.Dim(0) > vocab {
				logits = logits.Slice(mlx.Slice(0, vocab))
			}
			arg := logits.Argmax(0, false).AsType(mlx.DTypeInt32)
			mlx.Eval(arg)
			id = int32(arg.Int())
		})
		return id
	}
	keep := mlx.NewScope()
	defer keep.Close()
	var ids []int32
	var results []GenerateResult
	for si, seg := range o.Segments {
		start := time.Now()
		from := len(ids)
		ids = append(ids, seg...)
		hidden := t.prefillWindow(opts, states, ids, from, len(ids), keep)
		prefill := time.Since(start)
		if si == 0 {
			keep.Discard(hidden)
			if o.Progress != nil {
				o.Progress("context: %d tokens prefilled in %.1f s (MLX active %.2f GB, peak %.2f GB)", len(ids), prefill.Seconds(),
					float64(mlx.ActiveMemory())/1e9, float64(mlx.PeakMemory())/1e9)
			}
			continue
		}
		res := GenerateResult{Offset: len(ids), PrefillMs: float64(prefill.Microseconds()) / 1e3}
		decodeStart := time.Now()
		next := greedy(hidden)
		keep.Discard(hidden)
		for len(res.Tokens) < o.MaxTokens {
			text := t.m.tok.Decode([]int32{next})
			if t.m.tok.IsEOS(next) || strings.Contains(text, "\n") {
				break
			}
			res.Tokens = append(res.Tokens, next)
			ids = append(ids, next)
			h := t.prefillWindow(opts, states, ids, len(ids)-1, len(ids), keep)
			next = greedy(h)
			keep.Discard(h)
		}
		res.Text = t.m.tok.Decode(res.Tokens)
		res.MsPerTok = float64(time.Since(decodeStart).Microseconds()) / 1e3 / math.Max(1, float64(len(res.Tokens)))
		results = append(results, res)
		if o.Progress != nil {
			o.Progress("question %d: %q (%.0f ms/token)", si, res.Text, res.MsPerTok)
		}
	}
	return results, t.globalKVUsage(states).results(), nil
}

// Heads is the number of query heads of the global layers.
func (t *TeacherForced) Heads() int { return t.m.config.Heads }

// GlobalVisits is the number of full-attention visits per token.
func (t *TeacherForced) GlobalVisits() int { return t.m.globalKVVisits() }

// Positions is the number of scored positions (decode steps) of a run.
func (o TeacherForcedOptions) Positions() int { return o.positions() }
