package cache

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// tieredTokens is a deterministic stream of bf16 keys and values,
// [1, heads, n, dim] each, so that position p has the same values in
// every run.
type tieredTokens struct {
	heads, dim int
	k, v       []float32 // [n][heads][dim]
}

func newTieredTokens(n, heads, dim int, seed uint64) tieredTokens {
	r := rand.New(rand.NewPCG(seed, 7))
	t := tieredTokens{heads: heads, dim: dim, k: make([]float32, n*heads*dim), v: make([]float32, n*heads*dim)}
	for i := range t.k {
		t.k[i], t.v[i] = float32(r.NormFloat64()), float32(r.NormFloat64())
	}
	return t
}

// chunk returns positions [from, to) as [1, heads, to-from, dim] bf16.
func (t tieredTokens) chunk(from, to int) (k, v *mlx.Array) {
	pick := func(src []float32) *mlx.Array {
		out := make([]float32, 0, (to-from)*t.heads*t.dim)
		for h := range t.heads {
			for p := from; p < to; p++ {
				base := (p*t.heads + h) * t.dim
				out = append(out, src[base:base+t.dim]...)
			}
		}
		return mlx.FromValues(out, 1, t.heads, to-from, t.dim).AsType(mlx.DTypeBFloat16)
	}
	return pick(t.k), pick(t.v)
}

type attentionCache interface {
	Cache
	Attention
}

// feed appends [from, to) in chunks of the given sizes (the last repeats)
// and returns the history of the last update as float32 values.
func feed(c attentionCache, tok tieredTokens, from, to int, chunks ...int) (k, v []float32) {
	var h *nn.KVHistory
	for p, i := from, 0; p < to; i++ {
		n := chunks[min(i, len(chunks)-1)]
		end := min(p+n, to)
		kk, vv := tok.chunk(p, end)
		h = c.Update(newKVBatch(p, end-p), kk, vv)
		p = end
	}
	hk, hv := h.K().AsType(mlx.DTypeFloat32), h.V().AsType(mlx.DTypeFloat32)
	mlx.Eval(hk, hv)
	mlx.Eval(c.State()...)
	return hk.Floats(), hv.Floats()
}

func smallTiers() TierConfig {
	return TierConfig{Recent: 16, Q8: 48, Q4: 96, FloorBits: 3, Block: 8, GroupSize: 32}
}

// With thresholds past the context the tiered cache is a KVCache: same
// buffer layout, bit-identical histories, also across a live rewind.
func TestTieredAllBF16MatchesKVCache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTieredTokens(700, 2, 32, 1)
			cfg := smallTiers()
			cfg.Recent, cfg.Q8, cfg.Q4 = 1<<20, 1<<20, 1<<20
			a, b := NewTieredKVCache(cfg), NewKVCache()
			for _, step := range []struct{ from, to, chunk int }{{0, 300, 100}, {300, 310, 1}, {310, 600, 7}} {
				ak, av := feed(a, tok, step.from, step.to, step.chunk)
				bk, bv := feed(b, tok, step.from, step.to, step.chunk)
				if !slices.Equal(ak, bk) || !slices.Equal(av, bv) {
					t.Fatalf("history differs after [%d, %d)", step.from, step.to)
				}
			}
			if !a.Restore(nil, 450) || !b.Restore(nil, 450) {
				t.Fatal("rewind failed")
			}
			ak, av := feed(a, tok, 450, 700, 1, 30)
			bk, bv := feed(b, tok, 450, 700, 1, 30)
			if !slices.Equal(ak, bk) || !slices.Equal(av, bv) {
				t.Fatal("history differs after rewind")
			}
			if u := a.TierBytes(); len(u) != 1 || u[16].Tokens != 700 {
				t.Fatalf("tiers %v", u)
			}
		})
	})
}

func maxAbsDiffAt(a, b []float32, heads, n, dim, from, to int) float64 {
	var d float64
	for h := range heads {
		for p := from; p < to; p++ {
			for j := range dim {
				i := (h*n+p)*dim + j
				d = max(d, math.Abs(float64(a[i]-b[i])))
			}
		}
	}
	return d
}

// Streamed one token at a time, the tiers follow the ages exactly; bf16
// positions are exact and each tier's error is bounded by its precision.
func TestTieredStreamedTiers(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const n = 300
			tok := newTieredTokens(n+1, 2, 32, 2)
			cfg := smallTiers()
			c := NewTieredKVCache(cfg)
			ref := NewKVCache()
			feed(c, tok, 0, n, 1)
			feed(ref, tok, 0, n, 1)
			// One more update applies the demotion for offset n.
			gk, gv := feed(c, tok, n, n+1, 1)
			wk, wv := feed(ref, tok, n, n+1, 1)
			if len(gk) != len(wk) {
				t.Fatalf("history length %d, want %d", len(gk), len(wk))
			}
			want := cfg.TierCounts(n)
			want[16]++
			got := map[int]int{}
			for bits, u := range c.TierBytes() {
				got[bits] = u.Tokens
			}
			for bits := range want {
				if got[bits] != want[bits] {
					t.Fatalf("tiers %v, want %v", got, want)
				}
			}
			q8, q4, floor := cfg.cuts(n)
			for _, zone := range []struct {
				from, to int
				tol      float64
			}{{q8, n + 1, 0}, {q4, q8, 0.03}, {floor, q4, 0.45}, {0, floor, 0.9}} {
				dk := maxAbsDiffAt(gk, wk, 2, n+1, 32, zone.from, zone.to)
				dv := maxAbsDiffAt(gv, wv, 2, n+1, 32, zone.from, zone.to)
				t.Logf("[%d, %d): max |dk| %.4f |dv| %.4f", zone.from, zone.to, dk, dv)
				if dk > zone.tol || dv > zone.tol || (zone.tol > 0 && dk == 0) {
					t.Fatalf("[%d, %d): error %g / %g, tolerance %g", zone.from, zone.to, dk, dv, zone.tol)
				}
			}
			s := c.Stats()
			if s.Quantized != q8 || s.Requantized != q4+floor {
				// Every demoted token was quantized once from bf16; tokens below
				// q4Cut were requantized once (q8 -> q4), below floorCut twice.
				t.Fatalf("stats %+v (cuts %d %d %d)", s, q8, q4, floor)
			}
		})
	})
}

// A rewind into the last update (a rejected draft) leaves the same cache
// as a run that stopped there; a later update matches too.
func TestTieredRewindMatchesFreshRun(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTieredTokens(400, 2, 32, 3)
			cfg := smallTiers()
			a, b := NewTieredKVCache(cfg), NewTieredKVCache(cfg)
			feed(a, tok, 0, 150, 64, 1)
			feed(b, tok, 0, 150, 64, 1)
			for o := 150; o < 330; o += 3 {
				feed(a, tok, o, o+5, 5) // verify 5 drafts, accept 3
				if !a.Restore(nil, o+3) {
					t.Fatal("rewind failed")
				}
				feed(b, tok, o, o+3, 3)
			}
			ak, av := feed(a, tok, 330, 340, 1)
			bk, bv := feed(b, tok, 330, 340, 1)
			if !slices.Equal(ak, bk) || !slices.Equal(av, bv) {
				t.Fatal("rewound cache differs from the fresh run")
			}
		})
	})
}

// A rewind below the bf16 tail keeps demoted tokens at their precision and
// the cache keeps working; history lengths follow the offset.
func TestTieredDeepRewind(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTieredTokens(400, 2, 32, 4)
			c := NewTieredKVCache(smallTiers())
			feed(c, tok, 0, 300, 1)
			for _, target := range []int{297, 250, 61, 60, 0} {
				if !c.Restore(nil, target) || c.Offset() != target {
					t.Fatalf("rewind to %d", target)
				}
				k, _ := feed(c, tok, target, target+40, 1, 7)
				if len(k) != 2*(target+40)*32 {
					t.Fatalf("history %d values after rewind to %d", len(k), target)
				}
				ref := NewKVCache()
				wk, _ := feed(ref, tok, 0, target+40, 1000)
				if d := maxAbsDiffAt(k, wk, 2, target+40, 32, 0, target+40); d > 0.9 {
					t.Fatalf("rewind to %d: max error %g", target, d)
				}
			}
			if c.Restore(nil, c.Offset()+1) || c.Restore(&kvSnapshot{}, 0) {
				t.Fatal("restore past the offset or from a snapshot succeeded")
			}
		})
	})
}

// A big prefill chunk is tiered by age at the next update and quantized
// once from bf16; every scheduled offset gets a snapshot.
func TestTieredChunkAndSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTieredTokens(300, 2, 32, 5)
			cfg := smallTiers()
			c := NewTieredKVCache(cfg)
			c.PrepareSnapshots([]int{100, 200})
			feed(c, tok, 0, 256, 256)
			snaps := c.TakeSnapshots()
			if len(snaps) != 2 || snaps[0] == nil || snaps[1] == nil {
				t.Fatalf("snapshots %v", snaps)
			}
			for _, s := range snaps {
				s.Close()
			}
			feed(c, tok, 256, 257, 1)
			s := c.Stats()
			q8, _, _ := cfg.cuts(256)
			if s.Quantized != q8 || s.Requantized != 0 {
				t.Fatalf("stats %+v, want %d quantized from bf16 and none requantized", s, q8)
			}
			if bytes, ok := EstimateMemory(c, 4096, 2); !ok || bytes <= 0 {
				t.Fatalf("estimate %d %v", bytes, ok)
			}
			kv := NewKVCache()
			feed(kv, tok, 0, 257, 257)
			tiered, _ := EstimateMemory(c, 4096, 0)
			full, _ := EstimateMemory(kv, 4096, 0)
			if tiered >= full {
				t.Fatalf("tiered estimate %d >= bf16 %d", tiered, full)
			}
			if CanMergeWithoutCopy(c, nil, nil) {
				t.Fatal("a merge without the child's state should not be free")
			}
		})
	})
}

// Rows of a batched forward keep their own tiers.
func TestTieredBatch(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTieredTokens(200, 2, 32, 6)
			cfg := smallTiers()
			a, b := NewTieredKVCache(cfg), NewTieredKVCache(cfg)
			feed(a, tok, 0, 120, 1)
			feed(b, tok, 0, 80, 1)
			layers, err := Batch([][]Cache{{a}, {b}})
			if err != nil {
				t.Fatal(err)
			}
			k, v := tok.chunk(150, 151)
			bk, bv := mlx.Concatenate([]*mlx.Array{k, k}, 0), mlx.Concatenate([]*mlx.Array{v, v}, 0)
			bt := newKVBatch(0, 1)
			bt.InputIDs = mlx.Zeros(mlx.DTypeInt32, 2, 1)
			bt.SeqOffsets, bt.SeqQueryLens = []int32{120, 80}, []int32{1, 1}
			h := layers[0].(Attention).Update(bt, bk, bv)
			if rows := h.Rows(); len(rows) != 2 || rows[0].K().Dim(2) != 121 || rows[1].K().Dim(2) != 81 {
				t.Fatalf("batched rows %v", rows)
			}
		})
	})
}
