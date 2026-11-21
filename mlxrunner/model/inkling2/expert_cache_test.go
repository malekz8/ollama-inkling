package inkling2

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// cacheFixture is a tiny quantized oQ checkpoint whose expert banks are
// safetensors blob files on disk, named as the importer stores them.
type cacheFixture struct {
	c         textConfig
	quantized map[string]*mlx.Array // every tensor, manifest-loader names
	rest      map[string]*mlx.Array // without the expert banks
	blobs     map[string]string     // expert weight name -> blob file
	perExpert []int64
}

func newCacheFixture(t *mlxtest.T, dir string, c textConfig, seed uint64) *cacheFixture {
	t.Helper()
	quantized, _ := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, seed, 0.15)), tinyOQSpecs(c))
	f := &cacheFixture{c: c, quantized: quantized, rest: map[string]*mlx.Array{}, blobs: map[string]string{}}
	banks := map[string]bool{}
	for i := range c.NumLayers {
		var bytes int64
		for _, bank := range []string{"w13", "w2"} {
			base := expertBankName(i, bank)
			banks[base], banks[base+"_scale"], banks[base+"_qbias"] = true, true, true
			path := filepath.Join(dir, fmt.Sprintf("layer%d-%s.safetensors", i, bank))
			arrays := map[string]*mlx.Array{base: quantized[base], base + ".scale": quantized[base+"_scale"], base + ".bias": quantized[base+"_qbias"]}
			if err := mlx.SaveSafetensors(path, arrays); err != nil {
				t.Fatal(err)
			}
			// Like a manifest layer, only the weight is named; its companions
			// are found in the same blob.
			f.blobs[base] = path
			for _, a := range arrays {
				bytes += int64(a.NumBytes() / c.Experts)
			}
		}
		f.perExpert = append(f.perExpert, bytes)
	}
	for name, value := range quantized {
		if !banks[name] {
			f.rest[name] = value
		}
	}
	return f
}

// budget gives every layer `slots` slots under an equal-weight plan.
func (f *cacheFixture) config(mode expertMode, slots int) expertCacheConfig {
	cfg := defaultExpertCacheConfig()
	cfg.Mode = mode
	plan := &expertPlan{Version: 1}
	for i := range f.c.NumLayers {
		plan.Layers = append(plan.Layers, expertPlanLayer{Layer: i, Slots: 1})
		cfg.BudgetBytes += int64(slots) * f.perExpert[i]
	}
	cfg.Plan = plan
	return cfg
}

func (f *cacheFixture) cached(t *mlxtest.T, cfg expertCacheConfig) *targetModel {
	t.Helper()
	m := newTinyModel(t, f.c)
	if err := m.enableExpertCache(cfg, f.blobs); err != nil {
		t.Fatal(err)
	}
	m.experts.checkInPlace = true
	if err := m.LoadWeights(f.rest); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if n := m.experts.bankCopies; n != 0 {
			t.Errorf("%d slot writes copied their bank instead of updating it in place", n)
		}
		m.experts.Close()
	})
	return m
}

// run returns the logits of a cached prefill followed by single-token decode
// steps over the rest of ids.
func runPrompt(t fataler, m *targetModel, ids []int32, prefill int) []float32 {
	t.Helper()
	states := m.NewCaches()
	defer func() {
		for _, s := range states {
			s.Free()
		}
	}()
	layers := cache.Layers(states)
	var out []float32
	// One scope per forward, as the runner does, so a long run does not keep
	// every graph alive.
	step := func(from, to int) {
		mlx.Scoped(func() { out = append(out, tinyLogits(t, m, ids[from:to], layers, int32(from))...) })
	}
	step(0, prefill)
	for i := prefill; i < len(ids); i++ {
		step(i, i+1)
	}
	return out
}

func randomPrompt(r *rand.Rand, n, vocab int) []int32 {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(r.IntN(vocab))
	}
	return ids
}

func TestExpertCacheExactMatchesResident(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 5)
			ref := loadTiny(t, c, f.quantized)
			m := f.cached(t, f.config(expertModeExact, 3))
			if skipped := m.SkippedTensorNames(); !slices.Contains(skipped, expertBankName(0, "w13")+".scale") || !slices.Contains(skipped, expertBankName(5, "w2")) {
				t.Fatalf("expert banks are not skipped at load: %v", skipped)
			}
			for _, s := range m.experts.layers {
				if s.slots != 3 {
					t.Fatalf("layer %d has %d slots, want 3", s.layer, s.slots)
				}
			}
			r := rand.New(rand.NewPCG(9, 1))
			long := randomPrompt(r, 100, c.UnpaddedVocab)
			for _, tc := range []struct {
				name        string
				ids         []int32
				prefill     int
				wantGrouped bool
			}{
				{"short prefill", tinyPrompt, 9, false},
				{"one-token prefill", tinyPrompt[:5], 1, false},
				// 96 tokens take the sorted (grouped) gather in the full model.
				{"grouped prefill", long, 96, true},
			} {
				if got := ref.Layers[0].FeedForward.grouped(1, tc.prefill); got != (tc.wantGrouped && mlx.MetalIsAvailable()) {
					t.Fatalf("%s: grouped = %v", tc.name, got)
				}
				want := runPrompt(t, ref, tc.ids, tc.prefill)
				got := runPrompt(t, m, tc.ids, tc.prefill)
				if !slices.Equal(got, want) {
					t.Fatalf("%s: exact cache logits differ from the resident model (max |diff| %g)", tc.name, maxAbsDiff(got, want))
				}
			}
			s := m.experts.Stats()
			t.Logf("exact stats: %+v", s)
			if s.Misses == 0 || s.Loads == 0 || s.BytesRead == 0 || s.Hits == 0 {
				t.Fatalf("expected misses, loads and reads: %+v", s)
			}
		})
	})
}

func TestExpertCacheFastFullBudgetMatchesResident(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 6)
			ref := loadTiny(t, c, f.quantized)
			// A plan that pins and orders experts differently from their ids,
			// so slot ids differ from expert ids.
			cfg := f.config(expertModeFast, c.Experts)
			for i := range cfg.Plan.Layers {
				cfg.Plan.Layers[i].Warm = []int{7, 6, 5, 4, 3, 2, 1, 0}
			}
			m := f.cached(t, cfg)
			r := rand.New(rand.NewPCG(3, 3))
			for _, tc := range []struct {
				ids     []int32
				prefill int
			}{{tinyPrompt, 6}, {randomPrompt(r, 90, c.UnpaddedVocab), 80}} {
				want := runPrompt(t, ref, tc.ids, tc.prefill)
				got := runPrompt(t, m, tc.ids, tc.prefill)
				if !slices.Equal(got, want) {
					t.Fatalf("fast cache with every expert resident differs (max |diff| %g)", maxAbsDiff(got, want))
				}
			}
			if s := m.experts.Stats(); s.Misses != 0 || s.Loads != 0 || s.Slots != c.Experts*c.NumLayers {
				t.Fatalf("full budget stats: %+v", s)
			}
		})
	})
}

// cpuRoute is the model's routing on the CPU: the top-k of the selection and
// the softmax of the chosen experts' log-sigmoid logits.
func cpuRoute(selection, logits []float32, topK int, scale float32) ([]int, []float64) {
	order := make([]int, len(selection))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return selection[order[a]] > selection[order[b]] })
	chosen := order[:topK]
	weights := make([]float64, topK)
	var sum float64
	maxLog := math.Inf(-1)
	logs := make([]float64, topK)
	for i, e := range chosen {
		x := float64(logits[e])
		logs[i] = -math.Log1p(math.Exp(-x))
		maxLog = max(maxLog, logs[i])
	}
	for i := range logs {
		weights[i] = math.Exp(logs[i] - maxLog)
		sum += weights[i]
	}
	for i := range weights {
		weights[i] = weights[i] / sum * float64(scale)
	}
	return chosen, weights
}

func TestExpertCacheFastRoutesResidentOnly(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 7)
			cfg := f.config(expertModeFast, 3)
			cfg.Promote = 2
			m := f.cached(t, cfg)
			var fastVisits, misses, routes int
			var missMass float64
			m.experts.hook = func(ev routeEvent) {
				chosen := ev.chosen.AsType(mlx.DTypeInt32).Ints()
				if !ev.fast {
					// Exact visits count the model's own choices.
					for _, e := range chosen {
						routes++
						if !ev.resident[e] {
							misses++
						}
					}
					return
				}
				fastVisits++
				for _, e := range chosen {
					if !ev.resident[e] {
						t.Fatalf("layer %d pass %d: fast routing chose non-resident expert %d", ev.layer, ev.pass, e)
					}
				}
				selection := ev.selection.AsType(mlx.DTypeFloat32).Floats()
				logits := ev.logits.AsType(mlx.DTypeFloat32).Floats()
				rows := ev.selection.Dim(0)
				for row := range rows {
					e := c.Experts
					ids, weights := cpuRoute(selection[row*e:(row+1)*e], logits[row*e:(row+1)*e], c.TopK, c.RouteScale)
					for k, id := range ids {
						routes++
						if !ev.resident[id] {
							misses++
							missMass += weights[k]
						}
					}
				}
			}
			r := rand.New(rand.NewPCG(4, 4))
			for range 3 {
				runPrompt(t, m, randomPrompt(r, 30, c.UnpaddedVocab), 10)
			}
			m.experts.drain(true)
			s := m.experts.Stats()
			t.Logf("fast stats: %+v (cpu: %d routes, %d misses, mass %g)", s, routes, misses, missMass)
			if fastVisits == 0 || misses == 0 {
				t.Fatalf("expected fast visits with misses: %d visits, %d misses", fastVisits, misses)
			}
			// Exact (prefill) visits count their misses on the CPU; the fast
			// visits' counts come from the GPU counters.
			if s.Misses != uint64(misses) || s.Routes != uint64(routes) {
				t.Fatalf("miss count %d of %d routes, CPU recomputation %d of %d", s.Misses, s.Routes, misses, routes)
			}
			if math.Abs(s.MissMass-missMass) > 1e-3*max(1, missMass) {
				t.Fatalf("GPU miss mass %g, CPU recomputation %g", s.MissMass, missMass)
			}
			if s.Loads == 0 {
				t.Fatalf("fast mode promoted no experts: %+v", s)
			}
		})
	})
}

func TestExpertCacheExactChurn(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 8)
			ref := loadTiny(t, c, f.quantized)
			// Two slots per layer (the top-k minimum), one of them pinned.
			cfg := f.config(expertModeExact, 2)
			for i := range cfg.Plan.Layers {
				cfg.Plan.Layers[i].Pinned = []int{(i * 3) % c.Experts}
			}
			m := f.cached(t, cfg)
			r := rand.New(rand.NewPCG(10, 2))
			for trial := range 6 {
				n := 4 + r.IntN(70)
				prefill := 1 + r.IntN(n)
				ids := randomPrompt(r, n, c.UnpaddedVocab)
				want := runPrompt(t, ref, ids, prefill)
				got := runPrompt(t, m, ids, prefill)
				if !slices.Equal(got, want) {
					t.Fatalf("trial %d (%d tokens, prefill %d): logits differ (max |diff| %g)", trial, n, prefill, maxAbsDiff(got, want))
				}
			}
			for _, s := range m.experts.layers {
				if !s.pinned[0] || s.slotExpert[0] != (s.layer*3)%c.Experts {
					t.Fatalf("layer %d lost its pinned expert: slots %v", s.layer, s.slotExpert)
				}
				if s.resident != s.slots {
					t.Fatalf("layer %d: %d resident of %d slots", s.layer, s.resident, s.slots)
				}
				for slot, e := range s.slotExpert {
					if s.expertSlot[e] != slot {
						t.Fatalf("layer %d: slot map is inconsistent", s.layer)
					}
				}
			}
			t.Logf("churn stats: %+v", m.experts.Stats())
		})
	})
}

func TestExpertCacheRouteLog(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 9)
			cfg := f.config(expertModeExact, 3)
			cfg.RouteLog = filepath.Join(dir, "routes.jsonl")
			cfg.RouteLogEvery = 1000
			m := f.cached(t, cfg)
			runPrompt(t, m, tinyPrompt, 8)
			m.experts.Close()
			file, err := os.Open(cfg.RouteLog)
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			scanner := bufio.NewScanner(file)
			scanner.Buffer(nil, 1<<24)
			lines := 0
			for scanner.Scan() {
				lines++
				var line routeLogLine
				if err := json.Unmarshal(scanner.Bytes(), &line); err != nil {
					t.Fatal(err)
				}
				if line.Tokens != len(tinyPrompt) || line.Mode != "exact" {
					t.Fatalf("route log line: %d tokens, mode %s", line.Tokens, line.Mode)
				}
				visits := map[[2]int]bool{}
				for _, v := range line.Visits {
					visits[[2]int{v.Layer, v.Pass}] = true
					var n int64
					var mass float64
					for i := range v.Count {
						n += v.Count[i]
						mass += v.Mass[i]
					}
					if n != int64(len(tinyPrompt)*c.TopK) {
						t.Fatalf("layer %d pass %d: %d routes, want %d", v.Layer, v.Pass, n, len(tinyPrompt)*c.TopK)
					}
					// Every token's routing weights sum to the route scale.
					if want := float64(len(tinyPrompt)) * float64(c.RouteScale); math.Abs(mass-want) > 1e-3*want {
						t.Fatalf("layer %d pass %d: routing mass %g, want %g", v.Layer, v.Pass, mass, want)
					}
				}
				if len(visits) != len(m.plan) {
					t.Fatalf("route log has %d (layer, pass) visits, want %d", len(visits), len(m.plan))
				}
			}
			if lines != 1 {
				t.Fatalf("route log has %d lines, want 1", lines)
			}
		})
	})
}

func TestAllocateSlots(t *testing.T) {
	per := []int64{10, 10, 20, 10}
	weights := []float64{1, 3, 3, 1}
	slots, err := allocateSlots(per, weights, 10*8*4, 8, 2)
	if err != nil {
		t.Fatal(err)
	}
	var used int64
	for i, s := range slots {
		used += int64(s) * per[i]
		if s < 2 || s > 8 {
			t.Fatalf("slots %v out of range", slots)
		}
	}
	if used > 320 || slots[1] <= slots[0] {
		t.Fatalf("slots %v use %d bytes of 320", slots, used)
	}
	if all, _ := allocateSlots(per, weights, 1<<40, 8, 2); !slices.Equal(all, []int{8, 8, 8, 8}) {
		t.Fatalf("large budget: %v", all)
	}
	if _, err := allocateSlots(per, weights, 50, 8, 2); err == nil || !strings.Contains(err.Error(), "minimum") {
		t.Fatalf("small budget: %v", err)
	}
	order, pinned := slotOrder(&expertPlanLayer{Pinned: []int{5, 5, 9, 2}, Warm: []int{1, 2}}, 8, 4)
	if !slices.Equal(order, []int{5, 2, 1, 0}) || pinned != 2 {
		t.Fatalf("slot order %v pinned %d", order, pinned)
	}
}

func TestExpertCacheConfig(t *testing.T) {
	dir := t.TempDir()
	plan := filepath.Join(dir, "plan.json")
	if err := os.WriteFile(plan, []byte(`{"version":1,"budget_mb":1200,"layers":[{"layer":3,"slots":50,"pinned":[1,2]}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv(envExpertPlan, plan)
	t.Setenv(envExpertBudget, "")
	t.Setenv(envExpertMode, "")
	cfg, enabled, err := loadExpertCacheConfig(map[string]any{"expert_mode": "exact"})
	if err != nil || !enabled || cfg.BudgetBytes != 1200e6 || cfg.Mode != expertModeExact || cfg.Plan.layer(3).Slots != 50 {
		t.Fatalf("plan config: %+v enabled=%v err=%v", cfg, enabled, err)
	}
	t.Setenv(envExpertBudget, "300")
	t.Setenv(envExpertMode, "fast")
	cfg, enabled, err = loadExpertCacheConfig(map[string]any{"expert_mode": "exact"})
	if err != nil || !enabled || cfg.BudgetBytes != 300e6 || cfg.Mode != expertModeFast {
		t.Fatalf("env config: %+v enabled=%v err=%v", cfg, enabled, err)
	}
	t.Setenv(envExpertMode, "lossy")
	if _, _, err := loadExpertCacheConfig(nil); err == nil {
		t.Fatal("expected an error for an unknown mode")
	}
	t.Setenv(envExpertMode, "")
	t.Setenv(envExpertBudget, "")
	t.Setenv(envExpertPlan, filepath.Join(dir, "missing.json"))
	if _, _, err := loadExpertCacheConfig(nil); err == nil {
		t.Fatal("expected an error for a missing explicit plan")
	}
	t.Setenv(envExpertPlan, "")
	t.Setenv("HOME", dir)
	if _, enabled, err := loadExpertCacheConfig(nil); err != nil || enabled {
		t.Fatalf("no budget: enabled=%v err=%v", enabled, err)
	}
}

func TestExpertModeModelfileParameter(t *testing.T) {
	params, err := api.FormatParams(map[string][]string{"expert_mode": {"exact"}})
	if err != nil || params["expert_mode"] != "exact" {
		t.Fatalf("FormatParams: %v %v", params, err)
	}
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	data, _ := json.Marshal(params)
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	mf := &manifest.Manifest{Layers: []manifest.Layer{{MediaType: manifest.MediaTypeImageParams, Digest: digest}}}
	got, err := readModelParams(mf)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv(envExpertBudget, "100")
	t.Setenv(envExpertMode, "")
	t.Setenv(envExpertPlan, "")
	t.Setenv("HOME", t.TempDir())
	cfg, enabled, err := loadExpertCacheConfig(got)
	if err != nil || !enabled || cfg.Mode != expertModeExact {
		t.Fatalf("mode from the params layer: %+v %v %v", cfg, enabled, err)
	}
}
