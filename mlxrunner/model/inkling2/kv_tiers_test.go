package inkling2

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// tinyKVConfig is tinyOQConfig with global heads wide enough for 32-wide
// quantization groups. Global visits: layer 1, layer 3 in each of the three
// loop passes, layer 5 (five caches). Every expert is routed, so small
// changes of the hidden state cannot flip a top-k choice and the logits move
// smoothly with the KV error.
func tinyKVConfig() textConfig {
	c := tinyOQConfig()
	c.HeadDim = 32
	c.TopK = c.Experts
	return c
}

// tinyKVTiers crosses every tier boundary within a few hundred tokens.
func tinyKVTiers() cache.TierConfig {
	return cache.TierConfig{Recent: 16, Q8: 64, Q4: 128, FloorBits: 4, Block: 8, GroupSize: 32}
}

func loadTinyKV(t fataler) *targetModel {
	c := tinyKVConfig()
	quantized, _ := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, 5, 0.08)), tinyOQSpecs(c))
	return loadTiny(t, c, quantized)
}

func tinyKVStream(n int) []int32 {
	r := rand.New(rand.NewPCG(11, 3))
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(r.IntN(90))
	}
	return ids
}

// runKV feeds ids[from:to] in chunks (the last size repeats) and returns
// the logits of the last forward's final row.
func runKV(t fataler, m *targetModel, caches []cache.Cache, ids []int32, from, to int, chunks ...int) []float32 {
	var logits []float32
	for p, i := from, 0; p < to; i++ {
		end := min(p+chunks[min(i, len(chunks)-1)], to)
		mlx.Scoped(func() {
			all := tinyLogits(t, m, ids[p:end], cache.Layers(caches), int32(p))
			vocab := len(all) / (end - p)
			logits = slices.Clone(all[len(all)-vocab:])
			var state []*mlx.Array
			for _, c := range caches {
				state = append(state, c.State()...)
			}
			mlx.Eval(state...)
		})
		p = end
	}
	return logits
}

func newKVCaches(t fataler, m *targetModel, tiers *cache.TierConfig) []cache.Cache {
	if err := m.SetKVTiers(tiers); err != nil {
		t.Fatal(err)
	}
	return m.NewCaches()
}

func freeAll(caches []cache.Cache) {
	for _, c := range caches {
		c.Free()
	}
}

func maxRelDiff(a, b []float32) float64 {
	var d, scale float64
	for i := range a {
		d = max(d, math.Abs(float64(a[i]-b[i])))
		scale = max(scale, math.Abs(float64(b[i])))
	}
	return d / scale
}

// All-bf16 tiers give logits bit-identical to the stock KVCache, through
// chunked prefill, short blocks and decode.
func TestTieredKVAllBF16MatchesStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			ids := tinyKVStream(400)
			wide := tinyKVTiers()
			wide.Recent, wide.Q8, wide.Q4 = 1<<20, 1<<20, 1<<20
			stock, tiered := newKVCaches(t, m, nil), newKVCaches(t, m, &wide)
			defer freeAll(stock)
			defer freeAll(tiered)
			if !slices.ContainsFunc(tiered, func(c cache.Cache) bool { _, ok := c.(*cache.TieredKVCache); return ok }) {
				t.Fatal("no tiered cache")
			}
			for _, step := range []struct{ from, to, chunk int }{{0, 300, 128}, {300, 304, 4}, {304, 400, 1}} {
				want := runKV(t, m, stock, ids, step.from, step.to, step.chunk)
				got := runKV(t, m, tiered, ids, step.from, step.to, step.chunk)
				if !slices.Equal(got, want) {
					t.Fatalf("[%d, %d): tiered bf16 logits differ by %g", step.from, step.to, maxRelDiff(got, want))
				}
			}
		})
	})
}

// q8 tiers stay within a tight tolerance of bf16; lower floors move the
// logits more. Every global visit, the loop passes included, keeps its own
// cache with the tier sizes its age implies.
func TestTieredKVQuantizedLogits(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			const n = 360
			ids := tinyKVStream(n)
			ref := newKVCaches(t, m, nil)
			runKV(t, m, ref, ids, 0, 200, 200)
			want := runKV(t, m, ref, ids, 200, n, 1)
			freeAll(ref)

			q8 := tinyKVTiers()
			q8.Q8, q8.Q4 = 1<<20, 1<<20
			q4, q3 := tinyKVTiers(), tinyKVTiers()
			q3.FloorBits = 3
			var diffs []float64
			for _, cfg := range []cache.TierConfig{q8, q4, q3} {
				caches := newKVCaches(t, m, &cfg)
				runKV(t, m, caches, ids, 0, 200, 200)
				got := runKV(t, m, caches, ids, 200, n, 1)
				d := maxRelDiff(got, want)
				diffs = append(diffs, d)
				t.Logf("recent %d q8 %d q4 %d floor %d: max |dlogit| / max |logit| %.2e, tiers %s", cfg.Recent, cfg.Q8, cfg.Q4, cfg.FloorBits, d, FormatKVTierUsage(KVTierUsage(caches)))

				var global []*cache.TieredKVCache
				for _, c := range caches {
					if tc, ok := c.(*cache.TieredKVCache); ok {
						global = append(global, tc)
					}
				}
				if len(global) != m.globalKVVisits() || len(global) != 5 {
					t.Fatalf("%d tiered caches, want 5", len(global))
				}
				for i, tc := range global {
					counts := cfg.TierCounts(n - 1)
					counts[16]++
					for bits, u := range tc.TierBytes() {
						if u.Tokens != counts[bits] {
							t.Fatalf("cache %d tiers %v, want %v", i, tc.TierBytes(), counts)
						}
					}
				}
				freeAll(caches)
			}
			if diffs[0] == 0 || diffs[0] > 0.02 {
				t.Fatalf("q8 logits differ by %g", diffs[0])
			}
			if diffs[2] < diffs[0] {
				t.Fatalf("floor 3 (%g) closer than q8 (%g)", diffs[2], diffs[0])
			}
		})
	})
}

// A rejected-draft rollback (as commitSpeculation does it: live rewind,
// else the scheduled snapshot) leaves the tiered caches exactly as a run
// that stopped at the accepted offset.
func TestTieredKVRollbackMatchesFresh(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			ids := tinyKVStream(300)
			tiers := tinyKVTiers()
			a, b := newKVCaches(t, m, &tiers), newKVCaches(t, m, &tiers)
			defer freeAll(a)
			defer freeAll(b)
			runKV(t, m, a, ids, 0, 120, 120)
			runKV(t, m, b, ids, 0, 120, 120)
			const drafts = 4
			for o := 120; o < 240; {
				accepted := 1 + o%3
				offsets := make([]int, drafts)
				for i := range offsets {
					offsets[i] = o + i
				}
				for _, c := range a {
					c.PrepareSnapshots(offsets)
				}
				runKV(t, m, a, ids, o, o+drafts, drafts)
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
			for i := range a {
				if a[i].Offset() != b[i].Offset() {
					t.Fatalf("cache %d offset %d vs %d", i, a[i].Offset(), b[i].Offset())
				}
			}
			got := runKV(t, m, a, ids, a[0].Offset(), 260, 1)
			want := runKV(t, m, b, ids, b[0].Offset(), 260, 1)
			if !slices.Equal(got, want) {
				t.Fatalf("rolled-back caches differ from the fresh run by %g", maxRelDiff(got, want))
			}
		})
	})
}

// Prefix reuse across requests: the second request rewinds to the shared
// prefix (tiered caches live, recurrent ones from their prefill snapshot)
// and prefills its own suffix. Tokens demoted during the first request stay
// demoted, so the logits match a fresh tiered run on the second request
// within quantization tolerance (exactly when the rewind stays in the bf16
// tail).
func TestTieredKVPrefixReuse(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := loadTinyKV(t)
			first, second := tinyKVStream(320), slices.Clone(tinyKVStream(320))
			r := rand.New(rand.NewPCG(5, 5))
			for _, shared := range []int{300, 150} {
				for i := shared; i < len(second); i++ {
					second[i] = int32(r.IntN(90))
				}
				tiers := tinyKVTiers()
				live := newKVCaches(t, m, &tiers)
				for _, c := range live {
					c.PrepareSnapshots([]int{shared})
				}
				runKV(t, m, live, first, 0, 256, 128)
				runKV(t, m, live, first, 256, 320, 1)
				for _, c := range live {
					snaps := c.TakeSnapshots()
					if !c.Restore(nil, shared) && !c.Restore(snaps[0], shared) {
						t.Fatalf("restore %T to %d failed", c, shared)
					}
					for _, s := range snaps {
						if s != nil {
							s.Close()
						}
					}
				}
				got := runKV(t, m, live, second, shared, 320, 8, 1)
				fresh := newKVCaches(t, m, &tiers)
				runKV(t, m, fresh, second, 0, 256, 128)
				want := runKV(t, m, fresh, second, 256, 320, 1)
				ref := newKVCaches(t, m, nil)
				runKV(t, m, ref, second, 0, 256, 128)
				bf16 := runKV(t, m, ref, second, 256, 320, 1)
				d, q := maxRelDiff(got, want), maxRelDiff(want, bf16)
				t.Logf("shared %d: reused vs fresh tiered %.2e, fresh tiered vs bf16 %.2e", shared, d, q)
				if math.IsNaN(d) || d > 2*q+1e-3 {
					t.Fatalf("shared %d: reused caches differ by %g (tiered vs bf16 %g)", shared, d, q)
				}
				freeAll(live)
				freeAll(fresh)
				freeAll(ref)
			}
		})
	})
}

func TestLoadKVTiers(t *testing.T) {
	t.Setenv(envKV, "")
	if cfg, err := loadKVTiers(); cfg != nil || err != nil {
		t.Fatalf("default: %v %v", cfg, err)
	}
	t.Setenv(envKV, "tiered")
	t.Setenv(envKVFloor, "3")
	t.Setenv(envKVRecent, "128")
	cfg, err := loadKVTiers()
	if err != nil || cfg == nil || cfg.FloorBits != 3 || cfg.Recent != 128 || cfg.Q8 != 4096 || cfg.Q4 != 12288 {
		t.Fatalf("tiered: %+v %v", cfg, err)
	}
	t.Setenv(envKVFloor, "8")
	if _, err := loadKVTiers(); err == nil {
		t.Fatal("floor 8 accepted")
	}
	t.Setenv(envKVFloor, "")
	t.Setenv(envKV, "fp8")
	if _, err := loadKVTiers(); err == nil {
		t.Fatal("unknown mode accepted")
	}
}

// The KLD engine with tiered KV: the reference runs bf16; bf16 and
// all-bf16 tiers replay it exactly; real tiers give small positive KLD.
// Scoring only the last positions after a chunked prefill, buckets and the
// KV tier report work; greedy generation through the engine matches between
// bf16 and all-bf16 tiers.
func TestTeacherForcedKLDTieredKV(t *testing.T) {
	store := t.TempDir()
	t.Setenv("OLLAMA_MODELS", store)
	t.Setenv("HOME", t.TempDir())
	t.Setenv(envExpertPlan, "")
	t.Setenv(envExpertMode, "exact")
	t.Setenv(envRouteTrace, "")
	t.Setenv(envKV, "")
	t.Setenv(envExpertBudget, "")
	fixtureDir, blobDir, ref := t.TempDir(), t.TempDir(), filepath.Join(t.TempDir(), "ref.bin")
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyKVConfig()
			f := newCacheFixture(t, fixtureDir, c, 23)
			var budget int64
			for _, b := range f.perExpert {
				budget += int64(c.Experts) * b
			}
			os.Setenv(envExpertBudget, strconv.FormatFloat(float64(budget)/1e6, 'f', -1, 64))
			writeTinyManifest(t, blobDir, c, f.quantized, "tiny-inkling-kv:test")
			tf, err := OpenTeacherForced("tiny-inkling-kv:test")
			if err != nil {
				t.Fatal(err)
			}
			if err := tf.Load(); err != nil {
				t.Fatal(err)
			}
			defer tf.Close()

			tiers := tinyKVTiers()
			wide := tiers
			wide.Recent, wide.Q8, wide.Q4 = 1<<20, 1<<20, 1<<20
			kvs := []KVSetting{{}, {Tiers: &wide}, {Tiers: &tiers}}
			if b16, tb := tf.KVBytesFor(2000, kvs[0]), tf.KVBytesFor(2000, kvs[2]); tb >= b16 || tb <= 0 {
				t.Fatalf("KV estimate tiered %d vs bf16 %d", tb, b16)
			}
			exact, _ := ParseExpertPolicy("exact")
			opts := TeacherForcedOptions{
				Docs: [][]int32{tinyKVStream(300)}, Context: 300, TopK: 16, RefPath: ref,
				Policies: []ExpertPolicy{exact}, KV: kvs, ScoreLast: 40, ScoreAt: []int{150}, PrefillChunk: 64, Buckets: []int{270, 290},
			}
			if plan := opts.PrefillPlan(260, c.Heads); len(plan) != 5 || plan[4] != 260 {
				t.Fatalf("prefill plan %v", plan)
			}
			var results []PolicyResult
			if err := tf.Run(opts, func(r PolicyResult) error {
				results = append(results, r)
				line, _ := json.Marshal(r)
				t.Logf("%s", line)
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if len(results) != 4 || !results[0].Reference || results[0].KV != "bf16" || results[0].Positions != 80 {
				t.Fatalf("results %+v", results)
			}
			for _, r := range results[1:3] {
				if r.KLDMax != 0 || r.Top1Agree != 1 || r.NLLDelta != 0 {
					t.Fatalf("%s is not exact: %+v", r.KV, r)
				}
			}
			q := results[3]
			if q.KLDMean <= 0 || q.KLDMean > 0.05 || q.KV != kvs[2].String() || len(q.Buckets) != 3 || q.Buckets[0].Positions != 50 {
				t.Fatalf("tiered %+v", q)
			}
			bits := map[int]bool{}
			for _, x := range q.KVTiers {
				bits[x.Bits] = x.Tokens > 0
			}
			if !bits[16] || !bits[8] || !bits[4] || q.KVMB <= 0 || q.KVMB >= results[1].KVMB {
				t.Fatalf("tiered KV report %+v (bf16 %.3f MB)", q.KVTiers, results[1].KVMB)
			}

			ids := tinyKVStream(260)
			gen := GenerateOptions{Segments: [][]int32{ids[:200], ids[200:230], ids[230:]}, MaxTokens: 6, PrefillChunk: 64}
			var outs [][]GenerateResult
			for _, kv := range kvs {
				gen.KV = kv
				res, usage, err := tf.Generate(gen)
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%s: %+v, KV %+v", kv, res, usage)
				if len(res) != 2 || len(usage) == 0 {
					t.Fatalf("generate %s: %+v %+v", kv, res, usage)
				}
				outs = append(outs, res)
			}
			for i := range outs[0] {
				if !slices.Equal(outs[0][i].Tokens, outs[1][i].Tokens) {
					t.Fatalf("all-bf16 tiers generate %v, bf16 %v", outs[1][i].Tokens, outs[0][i].Tokens)
				}
			}

			// Chat-structured eval: score ranges (assistant messages) and pins.
			tf.m.markers = tinyMarkers
			chat, roles := tinyChatStream()
			var ranges [][2]int
			for i := 0; i+1 < len(chat); i++ {
				if roles[i+1] == roleModel && chat[i+1] != tinyMarkers.model {
					if n := len(ranges); n > 0 && ranges[n-1][1] == i {
						ranges[n-1][1] = i + 1
					} else {
						ranges = append(ranges, [2]int{i, i + 1})
					}
				}
			}
			scored := 0
			for _, r := range ranges {
				scored += r[1] - r[0]
			}
			pinned := mustPin(t, "system,user", 0)
			chatKV := []KVSetting{{Tiers: &tiers}, {Tiers: &tiers, Pin: pinned}}
			chatOpts := TeacherForcedOptions{
				Docs: [][]int32{chat}, Context: len(chat), TopK: 16, RefPath: ref,
				Policies: []ExpertPolicy{exact}, KV: chatKV, PrefillChunk: 64, ScoreRanges: ranges,
			}
			results = nil
			if err := tf.Run(chatOpts, func(r PolicyResult) error {
				results = append(results, r)
				line, _ := json.Marshal(r)
				t.Logf("chat: %s", line)
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if len(results) != 3 || results[0].Positions != scored || len(ranges) != 3 {
				t.Fatalf("chat results %+v (ranges %v)", results, ranges)
			}
			bf16Tokens := func(r PolicyResult) int {
				for _, x := range r.KVTiers {
					if x.Bits == 16 {
						return x.Tokens
					}
				}
				return 0
			}
			if results[2].KV != chatKV[1].String() || !strings.Contains(results[2].KV, "pin=system+user") ||
				bf16Tokens(results[2]) <= bf16Tokens(results[1])+5*90 || results[2].KLDMean <= 0 {
				t.Fatalf("pinned chat run %+v vs unpinned %+v", results[2], results[1])
			}
		})
	})
}
