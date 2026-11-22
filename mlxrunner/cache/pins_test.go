package cache

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Test classifier: id 1 opens a pinned message, id 2 closes any message
// (both markers belong to the message), id 3 opens an unpinned one.
func testPinStep(state uint8, id int32) (uint8, bool) {
	switch id {
	case 1:
		return 1, true
	case 3:
		return 3, false
	case 2:
		return 0, state == 1
	}
	return state, state == 1
}

// pinnedIDs builds a token stream with the given pinned messages [from, to)
// (markers at both ends) and unpinned messages elsewhere.
func pinnedIDs(n int, spans ...[2]int) (ids []int32, pinned []bool) {
	ids = make([]int32, n)
	pinned = make([]bool, n)
	for i := range ids {
		ids[i] = 10
	}
	ids[0] = 3
	for _, s := range spans {
		if s[0] > 0 {
			ids[s[0]-1] = 2 // close the unpinned message before
		}
		ids[s[0]], ids[s[1]-1] = 1, 2
		if s[1] < n {
			ids[s[1]] = 3
		}
		for p := s[0]; p < s[1]; p++ {
			pinned[p] = true
		}
	}
	return ids, pinned
}

// feedPinned is feed with the ids observed by the pin set first, as the
// model does at the start of each forward.
func feedPinned(c *TieredKVCache, tok tieredTokens, ids []int32, from, to int, chunks ...int) (k, v []float32) {
	var h *nn.KVHistory
	for p, i := from, 0; p < to; i++ {
		end := min(p+chunks[min(i, len(chunks)-1)], to)
		if pins := c.Pins(); pins != nil {
			pins.ResolveSettled()
			pins.Observe(p, mlx.FromValues(ids[p:end], 1, end-p), end-p)
		}
		kk, vv := tok.chunk(p, end)
		h = c.Update(newKVBatch(p, end-p), kk, vv)
		p = end
	}
	hk, hv := h.K().AsType(mlx.DTypeFloat32), h.V().AsType(mlx.DTypeFloat32)
	mlx.Eval(hk, hv)
	mlx.Eval(c.State()...)
	return hk.Floats(), hv.Floats()
}

// positionsEqual reports whether a and b ([1, heads, n, dim]) agree at the
// positions where want(p) holds.
func positionsEqual(a, b []float32, heads, n, dim int, want func(p int) bool) bool {
	for h := range heads {
		for p := range n {
			if !want(p) {
				continue
			}
			i := (h*n + p) * dim
			if !slices.Equal(a[i:i+dim], b[i:i+dim]) {
				return false
			}
		}
	}
	return true
}

// Pinned positions stay bf16 at any age; unpinned ones are demoted exactly
// as without pins (per-token quantization), also in blocks they share with
// pinned ones.
func TestTieredPinsStayBF16(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const n = 400
			tok := newTieredTokens(n, 2, 32, 5)
			ids, pinned := pinnedIDs(n, [2]int{5, 37}, [2]int{120, 123}, [2]int{200, 270})
			cfg := smallTiers()
			pinnedCache, plain, ref := NewTieredKVCache(cfg), NewTieredKVCache(cfg), NewKVCache()
			pinnedCache.SetPins(NewPins(testPinStep, 0))
			for _, chunks := range [][]int{{1}, {13, 1}, {64, 5}} {
				pinnedCache.Free()
				plain.Free()
				ref.Free()
				pk, pv := feedPinned(pinnedCache, tok, ids, 0, n, chunks...)
				qk, qv := feed(plain, tok, 0, n, chunks...)
				wk, wv := feed(ref, tok, 0, n, chunks...)
				isPinned := func(p int) bool { return pinned[p] }
				if !positionsEqual(pk, wk, 2, n, 32, isPinned) || !positionsEqual(pv, wv, 2, n, 32, isPinned) {
					t.Fatalf("chunks %v: pinned positions are not bf16", chunks)
				}
				unpinned := func(p int) bool { return !pinned[p] }
				if !positionsEqual(pk, qk, 2, n, 32, unpinned) || !positionsEqual(pv, qv, 2, n, 32, unpinned) {
					t.Fatalf("chunks %v: unpinned positions differ from the unpinned tiered run", chunks)
				}
				if positionsEqual(qk, wk, 2, n, 32, func(p int) bool { return p < 40 }) {
					t.Fatalf("chunks %v: old tokens were not demoted without pins", chunks)
				}
				q8, _, _ := cfg.cuts(n - chunks[len(chunks)-1])
				wantBF16 := 0
				for p := range n {
					if pinned[p] || p >= q8 {
						wantBF16++
					}
				}
				if got := pinnedCache.TierBytes()[16].Tokens; got < wantBF16 {
					t.Fatalf("chunks %v: %d bf16 tokens, want at least %d", chunks, got, wantBF16)
				}
			}
			// Everything pinned: bit-identical to KVCache at any tier ages.
			all := NewTieredKVCache(cfg)
			all.SetPins(NewPins(testPinStep, 0))
			allIDs, _ := pinnedIDs(n, [2]int{0, n})
			ak, av := feedPinned(all, tok, allIDs, 0, n, 7, 1)
			ref.Free()
			wk, wv := feed(ref, tok, 0, n, 7, 1)
			if !slices.Equal(ak, wk) || !slices.Equal(av, wv) {
				t.Fatal("all-pinned cache differs from KVCache")
			}
			if len(all.runs) == 0 {
				t.Fatal("all-pinned cache has no bf16 runs: pins were never exercised")
			}
		})
	})
}

// A rewind into the middle of a pinned message (and of a pending forward)
// truncates the pin set; continuing gives the same pins as a fresh run.
func TestTieredPinsRewind(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const n = 360
			tok := newTieredTokens(n, 2, 32, 6)
			ids, pinned := pinnedIDs(n, [2]int{20, 90}, [2]int{150, 240})
			cfg := smallTiers()
			a, b := NewTieredKVCache(cfg), NewTieredKVCache(cfg)
			a.SetPins(NewPins(testPinStep, 0))
			b.SetPins(NewPins(testPinStep, 0))
			// a: a different continuation after 170 (unpinned tokens), then a
			// rewind to 170, inside the second pinned message.
			other := slices.Clone(ids)
			for p := 170; p < 300; p++ {
				other[p] = 3
			}
			feedPinned(a, tok, other, 0, 300, 32, 1)
			if !a.Restore(nil, 170) {
				t.Fatal("rewind failed")
			}
			if s, _ := a.Pins().State(170); s != 1 {
				t.Fatalf("state at 170 after rewind %d, want 1 (inside a pinned message)", s)
			}
			ak, av := feedPinned(a, tok, ids, 170, n, 9, 1)
			bk, bv := feedPinned(b, tok, ids, 0, n, 32, 1)
			if !slices.Equal(a.Pins().spans, b.Pins().spans) {
				t.Fatalf("pins %v after rewind, fresh %v", a.Pins().spans, b.Pins().spans)
			}
			isPinned := func(p int) bool { return pinned[p] }
			if !positionsEqual(ak, bk, 2, n, 32, isPinned) || !positionsEqual(av, bv, 2, n, 32, isPinned) {
				t.Fatal("pinned positions differ after the rewind")
			}
			// A rewind into a forward whose ids are still pending.
			p := a.Pins()
			p.Observe(n, mlx.FromValues([]int32{10, 10, 2, 3}, 1, 4), 4)
			p.Truncate(n + 2)
			if got := p.end(); got != n+2 {
				t.Fatalf("end %d after truncating pending ids, want %d", got, n+2)
			}
			if s, ok := p.State(n + 2); !ok || s != 3 { // still in the unpinned message opened at 240
				t.Fatalf("state %d (%v) at %d", s, ok, n+2)
			}
		})
	})
}

// With a budget only the newest pinned tokens stay bf16.
func TestTieredPinBudget(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const n, budget = 400, 50
			tok := newTieredTokens(n, 2, 32, 7)
			ids, pinned := pinnedIDs(n, [2]int{10, 50}, [2]int{100, 130}, [2]int{180, 200})
			cfg := smallTiers()
			c, ref := NewTieredKVCache(cfg), NewKVCache()
			c.SetPins(NewPins(testPinStep, budget))
			gk, _ := feedPinned(c, tok, ids, 0, n, 1)
			wk, _ := feed(ref, tok, 0, n, 1)
			marked, kept := c.Pins().Count()
			if marked != 90 || kept != budget {
				t.Fatalf("pinned %d, kept %d; want 90, %d", marked, kept, budget)
			}
			// Kept: [180, 200) and the last 30 of [100, 130) -> cutoff 100.
			if !positionsEqual(gk, wk, 2, n, 32, func(p int) bool { return pinned[p] && p >= 100 }) {
				t.Fatal("pinned tokens within the budget are not bf16")
			}
			if positionsEqual(gk, wk, 2, n, 32, func(p int) bool { return p >= 10 && p < 50 }) {
				t.Fatal("pinned tokens beyond the budget were not demoted")
			}
			for _, x := range []struct {
				pos, limit, end int
				pinned          bool
			}{
				{0, 400, 100, false}, {100, 400, 130, true}, {130, 400, 180, false}, {185, 190, 190, true}, {200, 400, 400, false},
			} {
				got, end := c.Pins().Run(x.pos, x.limit)
				if got != x.pinned || end != x.end {
					t.Fatalf("Run(%d, %d) = %v, %d; want %v, %d", x.pos, x.limit, got, end, x.pinned, x.end)
				}
			}
		})
	})
}
