package mlxrunner

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// tieredWrite is one Update of a real tiered cache: tokens at offset.
type tieredWrite struct {
	offset int
	tokens []int32
}

// tieredPrefixEnv is Inkling's per-visit layout with real tiered global
// caches (sharing one pin set, as the model does): sliding-window and
// tiered visits, each followed by a recurrent conv state. The fakes check
// the trie bookkeeping; the real caches check the restored KV bit for bit.
type tieredPrefixEnv struct {
	pc      *prefixCache
	tracker *snapshotTracker
	pins    *cache.Pins
	tiered  []*cache.TieredKVCache
	writes  map[*cache.TieredKVCache][]tieredWrite
}

func prefixTiers() cache.TierConfig {
	return cache.TierConfig{Recent: 16, Q8: 40, Q4: 80, FloorBits: 4, Block: 8, GroupSize: 32}
}

// prefixPinStep pins the tokens of "messages" opened by a multiple of 7 and
// closed by a multiple of 5.
func prefixPinStep(state uint8, id int32) (uint8, bool) {
	switch {
	case id%7 == 0:
		return 1, true
	case id%5 == 0:
		return 0, state == 1
	}
	return state, state == 1
}

func newTieredPrefixEnv(pinned bool) *tieredPrefixEnv {
	e := &tieredPrefixEnv{tracker: &snapshotTracker{}, writes: map[*cache.TieredKVCache][]tieredWrite{}}
	if pinned {
		e.pins = cache.NewPins(prefixPinStep, 0)
	}
	var caches []cache.Cache
	for visit := range 4 {
		if visit%2 == 0 {
			caches = append(caches, &fakeSlidingWindowCache{maxSize: 4, tracker: e.tracker})
		} else {
			t := cache.NewTieredKVCache(prefixTiers())
			t.SetPins(e.pins)
			e.tiered = append(e.tiered, t)
			caches = append(caches, t)
		}
		caches = append(caches, &fakeRecurrentCache{tracker: e.tracker})
	}
	e.pc = &prefixCache{caches: caches}
	return e
}

// tokenKV is a deterministic key/value row per (position, token): [1, 2, n, 32].
func tokenKV(offset int, tokens []int32) (k, v *mlx.Array) {
	const heads, dim = 2, 32
	ks := make([]float32, 0, heads*len(tokens)*dim)
	vs := make([]float32, 0, heads*len(tokens)*dim)
	for h := range heads {
		for i, tok := range tokens {
			r := rand.New(rand.NewPCG(uint64(offset+i), uint64(tok)<<8|uint64(h)))
			for range dim {
				ks = append(ks, float32(r.NormFloat64()))
				vs = append(vs, float32(r.NormFloat64()))
			}
		}
	}
	return mlx.FromValues(ks, 1, heads, len(tokens), dim).AsType(mlx.DTypeBFloat16),
		mlx.FromValues(vs, 1, heads, len(tokens), dim).AsType(mlx.DTypeBFloat16)
}

// writeTiered is one forward of the tiered caches, as the model runs it:
// the pin set observes the ids first.
func writeTiered(caches []*cache.TieredKVCache, pins *cache.Pins, tokens []int32) {
	if len(caches) == 0 || len(tokens) == 0 {
		return
	}
	offset := caches[0].Offset()
	if pins != nil {
		pins.ResolveSettled()
		pins.Observe(offset, mlx.FromValues(tokens, 1, len(tokens)), len(tokens))
	}
	k, v := tokenKV(offset, tokens)
	for _, c := range caches {
		if c.Offset() != offset {
			panic("tiered caches out of step")
		}
		c.Update(nil, k, v)
		mlx.Eval(c.State()...)
	}
}

func (e *tieredPrefixEnv) feed(tokens []int32) {
	if len(tokens) == 0 {
		return
	}
	feedAll(e.pc.caches, tokens)
	for _, c := range e.tiered {
		e.writes[c] = append(e.writes[c], tieredWrite{offset: c.Offset(), tokens: slices.Clone(tokens)})
	}
	writeTiered(e.tiered, e.pins, tokens)
}

// run is hybridEnv.runRequest with the real caches fed too. It returns the
// number of writes logged before the request's first forward.
func (e *tieredPrefixEnv) run(inputs, generated []int32, peers ...*prefixCache) (cached, logged int) {
	session := e.pc.begin(inputs, nil, peers...)
	cached = e.pc.minCacheOffset()
	logged = len(e.writes[e.tiered[0]])
	session.schedulePrefillSnapshots(periodic(len(inputs)))
	if seed := len(inputs) - 1; cached < seed {
		e.feed(inputs[cached:seed])
	}
	session.attachPrefillSnapshots()
	if len(generated) > 0 {
		session.outputs = generated
		e.feed(inputs[len(inputs)-1:])
		e.feed(generated[:len(generated)-1])
	}
	session.close()
	return cached, logged
}

// replay builds a fresh cache from writes: those before cut (the last one
// cut there), then rest. It is the cache a run that never left the
// conversation would hold, had it stopped at cut and continued with rest.
func replay(writes []tieredWrite, cut int, rest []tieredWrite, pinned bool) *cache.TieredKVCache {
	c := cache.NewTieredKVCache(prefixTiers())
	var pins *cache.Pins
	if pinned {
		pins = cache.NewPins(prefixPinStep, 0)
		c.SetPins(pins)
	}
	one := []*cache.TieredKVCache{c}
	for _, w := range writes {
		if w.offset >= cut {
			break
		}
		writeTiered(one, pins, w.tokens[:min(len(w.tokens), cut-w.offset)])
	}
	for _, w := range rest {
		if w.offset != c.Offset() {
			panic("replay out of step")
		}
		writeTiered(one, pins, w.tokens)
	}
	return c
}

func historyFloats(c *cache.TieredKVCache) (k, v []float32) {
	h := c.View(nil)
	hk, hv := h.K().AsType(mlx.DTypeFloat32), h.V().AsType(mlx.DTypeFloat32)
	mlx.Eval(hk, hv)
	return hk.Floats(), hv.Floats()
}

// An agent conversation interrupted by another one resumes from the trie:
// the tiered caches page their snapshots back in instead of recomputing,
// and the result is bit-identical to a run that never left. A second slot
// borrows the conversation's prefix the same way.
func TestTieredPrefixCacheInterleavedConversations(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		for _, pinned := range []bool{false, true} {
			t.Logf("pinned %v", pinned)
			mlx.Scoped(func() {
				e := newTieredPrefixEnv(pinned)
				ts := &tokenStream{}
				a1 := ts.fresh(150)
				e.run(a1, ts.fresh(20))
				aWrites := slices.Clone(e.writes[e.tiered[0]])
				e.run(ts.fresh(130), ts.fresh(20)) // another conversation

				a2 := slices.Concat(a1, ts.fresh(8), ts.fresh(30))
				cached, logged := e.run(a2, ts.fresh(20))
				if bound := interval + preThinking; cached < len(a1)-bound {
					t.Fatalf("turn 2 resumed at %d, want >= %d (the tiered caches recomputed)", cached, len(a1)-bound)
				}
				for i, c := range e.tiered {
					ref := replay(aWrites, cached, e.writes[c][logged:], pinned)
					gk, gv := historyFloats(c)
					wk, wv := historyFloats(ref)
					if !slices.Equal(gk, wk) || !slices.Equal(gv, wv) {
						t.Fatalf("tiered visit %d: resumed history differs from a run that never left", i)
					}
					if pinned {
						gm, gp := e.pins.Count()
						wm, wp := ref.Pins().Count()
						if gm != wm || gp != wp || gm == 0 {
							t.Fatalf("pins %d/%d, want %d/%d", gm, gp, wm, wp)
						}
					}
					ref.Free()
				}

				// A second slot borrows the shared prefix from the first.
				peer := newTieredPrefixEnv(pinned)
				pc, _ := peer.run(slices.Concat(a2, ts.fresh(10)), ts.fresh(5), e.pc)
				if pc < len(a1)-interval-preThinking {
					t.Fatalf("peer slot borrowed %d tokens, want >= %d", pc, len(a1)-interval-preThinking)
				}
				peer.pc.close()
				e.pc.close()
			})
		}
	})
}
