package inkling2

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// tinyMarkers are chat marker ids above the tiny model's unpadded vocab
// (its embedding has rows up to 95), injected in place of a tokenizer.
var tinyMarkers = chatMarkers{system: 90, user: 91, model: 92, tool: 93, end: 94, endSampling: 95, ok: true}

type tinyMsg struct {
	role uint8
	n    int
}

// tinyChat renders messages as the template does: role marker, n content
// tokens, <|end_message|>, and <|content_model_end_sampling|> after an
// assistant message. roles gives each position's role (none for the end of
// sampling marker).
func tinyChat(seed uint64, msgs ...tinyMsg) (ids []int32, roles []uint8) {
	r := rand.New(rand.NewPCG(seed, 9))
	marker := map[uint8]int32{roleSystem: 90, roleUser: 91, roleModel: 92, roleTool: 93}
	for _, m := range msgs {
		ids, roles = append(ids, marker[m.role]), append(roles, m.role)
		for range m.n {
			ids, roles = append(ids, int32(r.IntN(90))), append(roles, m.role)
		}
		ids, roles = append(ids, 94), append(roles, m.role)
		if m.role == roleModel {
			ids, roles = append(ids, 95), append(roles, roleNone)
		}
	}
	return ids, roles
}

// tinyChatStream is a ~420-token chat: system prompt, user facts, a long
// assistant/tool stretch, a late user question and its answer.
func tinyChatStream() ([]int32, []uint8) {
	return tinyChat(21,
		tinyMsg{roleSystem, 30}, tinyMsg{roleUser, 45}, tinyMsg{roleModel, 60}, tinyMsg{roleTool, 90},
		tinyMsg{roleModel, 50}, tinyMsg{roleTool, 70}, tinyMsg{roleUser, 12}, tinyMsg{roleModel, 40})
}

func pinnedSet(p *cache.Pins, n int) []bool {
	out := make([]bool, n)
	for pos := 0; pos < n; {
		pinned, end := p.Run(pos, n)
		for ; pos < end; pos++ {
			out[pos] = pinned
		}
	}
	return out
}

func wantPinned(roles []uint8, pin KVPin) []bool {
	out := make([]bool, len(roles))
	for i, r := range roles {
		out[i] = pin.pins(r)
	}
	return out
}

func newPinCaches(t fataler, m *targetModel, tiers *cache.TierConfig, pin KVPin) []cache.Cache {
	m.markers = tinyMarkers
	m.SetKVPin(pin)
	return newKVCaches(t, m, tiers)
}

func tieredCaches(caches []cache.Cache) []*cache.TieredKVCache {
	var out []*cache.TieredKVCache
	for _, c := range caches {
		if t, ok := c.(*cache.TieredKVCache); ok {
			out = append(out, t)
		}
	}
	return out
}

func mustPin(t fataler, spec string, max int) KVPin {
	p, err := ParseKVPin(spec, max)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// The role bitmap follows the markers across chunk boundaries; every global
// cache keeps the pinned tokens bf16 and demotes the others; a chat that is
// all pinned gives logits bit-identical to stock bf16 KV even with tiny tier
// ages, and wide tiers with pins stay bit-identical too.
func TestKVPinsChatRoles(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			ids, roles := tinyChatStream()
			n := len(ids)
			tiers := tinyKVTiers()
			for _, spec := range []string{"system,user", "system+user+tool", "user"} {
				pin := mustPin(t, spec, 0)
				caches := newPinCaches(t, m, &tiers, pin)
				runKV(t, m, caches, ids, 0, n-20, 37, 1)
				runKV(t, m, caches, ids, n-20, n, 1)
				tc := tieredCaches(caches)
				if len(tc) != 5 || tc[0].Pins() == nil || slices.ContainsFunc(tc, func(c *cache.TieredKVCache) bool { return c.Pins() != tc[0].Pins() }) {
					t.Fatalf("%s: want 5 tiered caches sharing one pin set", spec)
				}
				want := wantPinned(roles, pin)
				if got := pinnedSet(tc[0].Pins(), n); !slices.Equal(got, want) {
					t.Fatalf("%s: pinned positions differ from the roles", spec)
				}
				pinned := 0
				for _, w := range want {
					if w {
						pinned++
					}
				}
				for i, c := range tc {
					u := c.TierBytes()
					quantized := n - u[16].Tokens
					if u[16].Tokens < pinned || quantized < n-pinned-tiers.Recent-2*tiers.Block {
						t.Fatalf("%s: cache %d holds %v; %d of %d tokens pinned", spec, i, u, pinned, n)
					}
				}
				freeAll(caches)
			}

			// All pinned (one long user message): bit-identical to stock.
			all, _ := tinyChat(22, tinyMsg{roleUser, 300})
			stock := newKVCaches(t, m, nil)
			want := runKV(t, m, stock, all, 0, len(all), 37, 1)
			pinnedCaches := newPinCaches(t, m, &tiers, mustPin(t, "user", 0))
			got := runKV(t, m, pinnedCaches, all, 0, len(all), 37, 1)
			if !slices.Equal(got, want) {
				t.Fatalf("all-pinned tiered logits differ from stock by %g", maxRelDiff(got, want))
			}
			if tieredCaches(pinnedCaches)[0].Stats().Pinned == 0 {
				t.Fatal("no token left the bf16 tail pinned: pins not exercised")
			}
			freeAll(pinnedCaches)

			// Wide tiers with pins: bit-identical to stock on the chat.
			wide := tinyKVTiers()
			wide.Recent, wide.Q8, wide.Q4 = 1<<20, 1<<20, 1<<20
			freeAll(stock)
			want = runKV(t, m, stock, ids, 0, n, 37, 1)
			wideCaches := newPinCaches(t, m, &wide, mustPin(t, "system,user", 0))
			if got := runKV(t, m, wideCaches, ids, 0, n, 37, 1); !slices.Equal(got, want) {
				t.Fatalf("wide tiers with pins differ from stock by %g", maxRelDiff(got, want))
			}
			freeAll(wideCaches)
			freeAll(stock)
		})
	})
}

// Draft rollbacks (live rewinds into the last forward) through a user
// message give the same pins and bit-identical logits as a fresh run; a
// deep rewind (prefix reuse) into the middle of a user message resumes the
// role state, so the continued pins equal a fresh run's.
func TestKVPinsRewind(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			ids, roles := tinyChatStream()
			n := len(ids)
			tiers := tinyKVTiers()
			pin := mustPin(t, "system,user", 0)
			a, b := newPinCaches(t, m, &tiers, pin), newPinCaches(t, m, &tiers, pin)
			defer freeAll(a)
			defer freeAll(b)
			// The late user message starts at 360 (system 32 + user 47 + model 63 +
			// tool 92 + model 53 + tool 72 = 359 tokens before its marker).
			const user = 359
			if roles[user] != roleUser || roles[user-1] != roleTool {
				t.Fatalf("stream layout changed: roles %d %d", roles[user-1], roles[user])
			}
			runKV(t, m, a, ids, 0, user-8, 64)
			runKV(t, m, b, ids, 0, user-8, 64)
			const drafts = 5
			for o := user - 8; o < user+16; {
				accepted := 1 + o%3
				// The drafts are wrong tokens: unpinned-role markers.
				draft := slices.Clone(ids)
				for i := o + accepted; i < o+drafts; i++ {
					draft[i] = tinyMarkers.tool
				}
				offsets := make([]int, drafts)
				for i := range offsets {
					offsets[i] = o + i
				}
				for _, c := range a {
					c.PrepareSnapshots(offsets)
				}
				runKV(t, m, a, draft, o, o+drafts, drafts)
				for _, c := range a {
					snaps := c.TakeSnapshots()
					if !c.Restore(nil, o+accepted) && !c.Restore(snaps[accepted], o+accepted) {
						t.Fatalf("restore %T to %d failed", c, o+accepted)
					}
					for _, s := range snaps {
						if s != nil {
							s.Close()
						}
					}
				}
				runKV(t, m, b, ids, o, o+accepted, accepted)
				o += accepted
			}
			pa, pb := tieredCaches(a)[0].Pins(), tieredCaches(b)[0].Pins()
			off := a[0].Offset()
			if !slices.Equal(pinnedSet(pa, off), pinnedSet(pb, off)) {
				t.Fatal("pins after draft rollbacks differ from the fresh run")
			}
			got := runKV(t, m, a, ids, off, n, 1)
			want := runKV(t, m, b, ids, off, n, 1)
			if !slices.Equal(got, want) {
				t.Fatalf("rolled-back caches differ from the fresh run by %g", maxRelDiff(got, want))
			}

			// Deep rewind into the late user message (tiered caches live; the
			// others recompute, as the prefix cache would), then the rest again.
			for _, c := range tieredCaches(a) {
				if !c.Restore(nil, user+5) {
					t.Fatal("deep restore failed")
				}
			}
			if s, ok := pa.State(user + 5); !ok || s != roleUser {
				t.Fatalf("role state at %d after rewind %d (%v), want user", user+5, s, ok)
			}
			pa.Observe(user+5, mlx.FromValues(ids[user+5:], 1, n-user-5), n-user-5)
			if !slices.Equal(pinnedSet(pa, n), wantPinned(roles, pin)) {
				t.Fatal("pins after a deep rewind differ from the roles")
			}
		})
	})
}

// Rows of a batched forward feed their own pin sets, at their own offsets,
// without the padding of shorter rows.
func TestKVPinsBatchRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			tiers := tinyKVTiers()
			pin := mustPin(t, "system,user", 0)
			ids0, roles0 := tinyChat(31, tinyMsg{roleSystem, 6}, tinyMsg{roleUser, 9}, tinyMsg{roleModel, 12})
			ids1, roles1 := tinyChat(32, tinyMsg{roleModel, 4}, tinyMsg{roleUser, 20})
			a, b := newPinCaches(t, m, &tiers, pin), newPinCaches(t, m, &tiers, pin)
			layers, err := cache.Batch([][]cache.Cache{a, b})
			if err != nil {
				t.Fatal(err)
			}
			// Two forwards: rows 0 and 1 at different offsets, row 1 padded.
			feed := func(from0, from1, l, q1 int) {
				row := func(ids []int32, from, q int) []int32 {
					out := make([]int32, l)
					copy(out, ids[from:from+q])
					for i := q; i < l; i++ {
						out[i] = tinyMarkers.user // padding must not count
					}
					return out
				}
				b := &batch.Batch{
					InputIDs:     mlx.FromValues(append(row(ids0, from0, l), row(ids1, from1, q1)...), 2, l),
					SeqOffsets:   []int32{int32(from0), int32(from1)},
					SeqQueryLens: []int32{int32(l), int32(q1)},
				}
				m.observePins(b, layers)
			}
			feed(0, 0, 10, 7)
			feed(10, 7, len(ids0)-10, len(ids1)-7)
			pa, pb := tieredCaches(a)[0].Pins(), tieredCaches(b)[0].Pins()
			if !slices.Equal(pinnedSet(pa, len(ids0)), wantPinned(roles0, pin)) {
				t.Fatal("row 0 pins differ from its roles")
			}
			if !slices.Equal(pinnedSet(pb, len(ids1)), wantPinned(roles1, pin)) {
				t.Fatal("row 1 pins differ from its roles")
			}
			if marked, _ := pb.Count(); marked != 22 {
				t.Fatalf("row 1 marked %d, want 22 (padding counted?)", marked)
			}
		})
	})
}

// The pin budget keeps only the newest pinned tokens bf16.
func TestKVPinsBudget(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			ids, roles := tinyChatStream()
			n := len(ids)
			tiers := tinyKVTiers()
			const budget = 40
			caches := newPinCaches(t, m, &tiers, mustPin(t, "system,user", budget))
			defer freeAll(caches)
			runKV(t, m, caches, ids, 0, n, 64, 1)
			p := tieredCaches(caches)[0].Pins()
			marked, kept := p.Count()
			want := 0
			for _, r := range roles {
				if r == roleSystem || r == roleUser {
					want++
				}
			}
			if marked != want || kept != budget {
				t.Fatalf("marked %d kept %d, want %d and %d", marked, kept, want, budget)
			}
			got := pinnedSet(p, n)
			if got[0] || got[31] {
				t.Fatal("the oldest pinned tokens (system prompt) are still pinned past the budget")
			}
			for _, c := range tieredCaches(caches) {
				if u := c.TierBytes()[16].Tokens; u > budget+tiers.Recent+2*tiers.Block {
					t.Fatalf("bf16 tokens %d exceed budget %d plus the recent window", u, budget)
				}
			}
		})
	})
}

func TestKVPinFromEnv(t *testing.T) {
	t.Setenv(envKVPin, "")
	t.Setenv(envKVPinMax, "")
	p, err := KVPinFromEnv()
	if err != nil || p.String() != "system+user:max8192" {
		t.Fatalf("default %v %v", p, err)
	}
	t.Setenv(envKVPin, "none")
	if p, err := KVPinFromEnv(); err != nil || p.Enabled() {
		t.Fatalf("none: %v %v", p, err)
	}
	t.Setenv(envKVPin, "tool,user")
	t.Setenv(envKVPinMax, "0")
	if p, err := KVPinFromEnv(); err != nil || p.String() != "user+tool:max0" {
		t.Fatalf("tool,user: %v %v", p, err)
	}
	t.Setenv(envKVPin, "assistant")
	if _, err := KVPinFromEnv(); err == nil {
		t.Fatal("unknown role accepted")
	}
}
