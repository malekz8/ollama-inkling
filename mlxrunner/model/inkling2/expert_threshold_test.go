package inkling2

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestThresholdPolicyFetch(t *testing.T) {
	w := []float64{0.05, 0.4, 0.1, 0.3, 0.15}
	resident := []bool{false, false, true, false, false}
	fetch := make([]bool, len(w))
	for _, tc := range []struct {
		p    thresholdPolicy
		want []bool
	}{
		{thresholdPolicy{Rule: thresholdWeight, Tau: 0}, []bool{true, true, false, true, true}},
		{thresholdPolicy{Rule: thresholdWeight, Tau: 0.15}, []bool{false, true, false, true, true}},
		{thresholdPolicy{Rule: thresholdWeight, Tau: 1}, []bool{false, false, false, false, false}},
		// Kept 0.1 resident; heaviest missing first until >= 1-tau.
		{thresholdPolicy{Rule: thresholdMass, Tau: 0}, []bool{true, true, false, true, true}},
		{thresholdPolicy{Rule: thresholdMass, Tau: 0.5}, []bool{false, true, false, false, false}},
		{thresholdPolicy{Rule: thresholdMass, Tau: 0.2}, []bool{false, true, false, true, false}},
		{thresholdPolicy{Rule: thresholdMass, Tau: 0.1}, []bool{false, true, false, true, true}},
		{thresholdPolicy{Rule: thresholdMass, Tau: 1}, []bool{false, false, false, false, false}},
		// Ranks: 0.4 (1) -> 0, 0.3 (3) -> 1, 0.15 (4) -> 2, 0.1 (2) -> 3, 0.05 (0) -> 4.
		{thresholdPolicy{Rule: thresholdRank, Tau: 0}, []bool{false, false, false, false, false}},
		{thresholdPolicy{Rule: thresholdRank, Tau: 2}, []bool{false, true, false, true, false}},
		{thresholdPolicy{Rule: thresholdRank, Tau: 5}, []bool{true, true, false, true, true}},
	} {
		tc.p.fetch(w, resident, fetch)
		if !slices.Equal(fetch, tc.want) {
			t.Errorf("%s: fetch %v, want %v", tc.p, fetch, tc.want)
		}
	}
}

func TestThresholdConfig(t *testing.T) {
	for _, tc := range []struct {
		rule, tau, renorm string
		want              thresholdPolicy
		bad               bool
	}{
		{"", "", "", defaultThresholdPolicy, false},
		{"mass", "0.1", "1", thresholdPolicy{Rule: thresholdMass, Tau: 0.1, Renorm: true}, false},
		{"rank", "", "", thresholdPolicy{Rule: thresholdRank, Tau: 2}, false},
		{"rank", "1.5", "", thresholdPolicy{}, true},
		{"top", "1", "", thresholdPolicy{}, true},
		{"weight", "-1", "", thresholdPolicy{}, true},
		{"weight", "0.2", "2", thresholdPolicy{}, true},
	} {
		got, err := parseThresholdPolicy(tc.rule, tc.tau, tc.renorm)
		if (err != nil) != tc.bad || (!tc.bad && !reflect.DeepEqual(got, tc.want)) {
			t.Errorf("%q %q %q: %+v %v", tc.rule, tc.tau, tc.renorm, got, err)
		}
	}
	t.Setenv(envExpertBudget, "100")
	t.Setenv(envExpertPlan, "")
	t.Setenv("HOME", t.TempDir())
	t.Setenv(envExpertMode, "threshold")
	t.Setenv(envThresholdRule, "mass")
	t.Setenv(envThreshold, "0.05")
	t.Setenv(envRouteTrace, "/x/trace.bin")
	cfg, enabled, err := loadExpertCacheConfig(nil)
	if err != nil || !enabled || cfg.Mode != expertModeThreshold || !reflect.DeepEqual(cfg.Threshold, thresholdPolicy{Rule: thresholdMass, Tau: 0.05}) || cfg.RouteTrace != "/x/trace.bin" {
		t.Fatalf("threshold env config: %+v %v %v", cfg, enabled, err)
	}
	for spec, want := range map[string]string{
		"exact": "exact", "fast": "fast:substitute", "fast:drop-renorm": "fast:drop-renorm",
		"weight:0.05": "threshold:weight:0.05", "threshold:mass:0.1:renorm": "threshold:mass:0.1:renorm", "rank:2": "threshold:rank:2",
	} {
		p, err := ParseExpertPolicy(spec)
		if err != nil || p.String() != want {
			t.Errorf("policy %q: %v %v", spec, p, err)
		}
	}
	for _, spec := range []string{"exact:1", "threshold:weight", "mass:0.1:x", "slow"} {
		if _, err := ParseExpertPolicy(spec); err == nil {
			t.Errorf("policy %q: expected an error", spec)
		}
	}
}

func thresholdConfig(f *cacheFixture, slots int, p thresholdPolicy) expertCacheConfig {
	cfg := f.config(expertModeThreshold, slots)
	cfg.Threshold = p
	return cfg
}

// Threshold 0 (weight, mass) and rank >= top-k fetch every missing expert,
// so the logits are those of the resident model, for decode steps and for
// short and grouped (segmented) prefills.
func TestExpertCacheThresholdZeroMatchesResident(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 11)
			ref := loadTiny(t, c, f.quantized)
			r := rand.New(rand.NewPCG(12, 1))
			long := randomPrompt(r, 100, c.UnpaddedVocab)
			for _, p := range []thresholdPolicy{
				{Rule: thresholdWeight, Tau: 0},
				{Rule: thresholdMass, Tau: 0, Renorm: true},
				{Rule: thresholdRank, Tau: float64(c.TopK)},
			} {
				m := f.cached(t, thresholdConfig(f, 3, p))
				for _, tc := range []struct {
					ids     []int32
					prefill int
				}{{tinyPrompt, 4}, {long, 96}, {long[:40], 1}} {
					want := runPrompt(t, ref, tc.ids, tc.prefill)
					got := runPrompt(t, m, tc.ids, tc.prefill)
					if !slices.Equal(got, want) {
						t.Fatalf("%s prefill %d: logits differ from the resident model (max |diff| %g)", p, tc.prefill, maxAbsDiff(got, want))
					}
				}
				if s := m.experts.Stats(); s.Dropped != 0 || s.Loads == 0 {
					t.Fatalf("%s: %+v", p, s)
				}
			}
		})
	})
}

// Threshold 1 (weight, mass) and rank 0 never fetch: the same as the fast
// mode's drop (and drop-renorm) without promotions.
func TestExpertCacheThresholdOneMatchesFastDrop(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 13)
			r := rand.New(rand.NewPCG(14, 1))
			ids := randomPrompt(r, 80, c.UnpaddedVocab)
			for _, renorm := range []bool{false, true} {
				fastCfg := f.config(expertModeFast, 3)
				fastCfg.Promote, fastCfg.FastTokens, fastCfg.FastPolicy = 0, 1<<20, fastDrop
				if renorm {
					fastCfg.FastPolicy = fastDropRenorm
				}
				fast := f.cached(t, fastCfg)
				want := runPrompt(t, fast, ids, 70)
				for _, p := range []thresholdPolicy{
					{Rule: thresholdWeight, Tau: 1, Renorm: renorm},
					{Rule: thresholdMass, Tau: 1, Renorm: renorm},
					{Rule: thresholdRank, Tau: 0, Renorm: renorm},
				} {
					m := f.cached(t, thresholdConfig(f, 3, p))
					got := runPrompt(t, m, ids, 70)
					if !slices.Equal(got, want) {
						t.Fatalf("%s: logits differ from fast %s (max |diff| %g)", p, fastCfg.FastPolicy, maxAbsDiff(got, want))
					}
					s := m.experts.Stats()
					if s.Loads != 0 || s.Dropped == 0 || s.Dropped != s.Misses {
						t.Fatalf("%s: %+v", p, s)
					}
				}
			}
		})
	})
}

// Intermediate thresholds read fewer experts than exact routing, drop some
// routes and account for them, and keep the logits finite.
func TestExpertCacheThresholdPartial(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 15)
			r := rand.New(rand.NewPCG(16, 1))
			ids := randomPrompt(r, 60, c.UnpaddedVocab)
			exact := f.cached(t, f.config(expertModeExact, 3))
			runPrompt(t, exact, ids, 1)
			exactLoads := exact.experts.Stats().Loads
			for _, p := range []thresholdPolicy{
				{Rule: thresholdWeight, Tau: 0.45},
				{Rule: thresholdMass, Tau: 0.4, Renorm: true},
				{Rule: thresholdRank, Tau: 1},
			} {
				m := f.cached(t, thresholdConfig(f, 3, p))
				var dropped int
				var droppedMass float64
				m.experts.hook = func(ev routeEvent) {
					// Recompute the decisions on the CPU from the routing.
					sel := ev.selection.AsType(mlx.DTypeFloat32).Floats()
					lg := ev.logits.AsType(mlx.DTypeFloat32).Floats()
					e := c.Experts
					for row := range ev.selection.Dim(0) {
						chosen, w := cpuRoute(sel[row*e:(row+1)*e], lg[row*e:(row+1)*e], c.TopK, c.RouteScale)
						norm := make([]float64, len(w))
						res := make([]bool, len(w))
						for k := range w {
							norm[k] = w[k] / float64(c.RouteScale)
							res[k] = ev.resident[chosen[k]]
						}
						fetch := make([]bool, len(w))
						p.fetch(norm, res, fetch)
						for k := range w {
							if !res[k] && !fetch[k] {
								dropped++
								droppedMass += norm[k]
							}
						}
					}
				}
				got := runPrompt(t, m, ids, 1)
				for _, v := range got {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("%s: non-finite logits", p)
					}
				}
				s := m.experts.Stats()
				t.Logf("%s: loads %d (exact %d), dropped %d, dropped mass %.3f per token", p, s.Loads, exactLoads, s.Dropped, s.PerToken(s.DroppedMass))
				if s.Dropped == 0 || s.Loads == 0 || s.Loads >= exactLoads {
					t.Fatalf("%s: %+v (exact loads %d)", p, s, exactLoads)
				}
				if int(s.Dropped) != dropped || math.Abs(s.DroppedMass-droppedMass) > 1e-3*max(1, droppedMass) {
					t.Fatalf("%s: dropped %d mass %g, CPU %d mass %g", p, s.Dropped, s.DroppedMass, dropped, droppedMass)
				}
				if s.TokenVisits != uint64(len(ids)*len(m.plan)) {
					t.Fatalf("%s: %d token visits, want %d", p, s.TokenVisits, len(ids)*len(m.plan))
				}
			}
		})
	})
}

// setPolicy restores the load-time slots, so a policy run after another one
// sees the same residency as on a fresh model.
func TestExpertCacheSetPolicyResets(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 17)
			cfg := f.config(expertModeExact, 3)
			for i := range cfg.Plan.Layers {
				cfg.Plan.Layers[i].Pinned = []int{i % c.Experts}
				cfg.Plan.Layers[i].Warm = []int{(i + 3) % c.Experts}
			}
			r := rand.New(rand.NewPCG(18, 1))
			ids := randomPrompt(r, 40, c.UnpaddedVocab)
			drop := ExpertPolicy{mode: expertModeThreshold, threshold: thresholdPolicy{Rule: thresholdMass, Tau: 0.3}}
			fresh := f.cached(t, thresholdConfig(f, 3, drop.threshold))
			fresh.experts.cfg.Plan = cfg.Plan
			if err := fresh.SetExpertPolicy(drop); err != nil {
				t.Fatal(err)
			}
			want := runPrompt(t, fresh, ids, 1)
			wantStats := fresh.experts.Stats()

			m := f.cached(t, cfg)
			runPrompt(t, m, randomPrompt(r, 50, c.UnpaddedVocab), 1)
			fastPolicy := ExpertPolicy{mode: expertModeFast, fast: fastSubstitute}
			if err := m.SetExpertPolicy(fastPolicy); err != nil {
				t.Fatal(err)
			}
			runPrompt(t, m, randomPrompt(r, 30, c.UnpaddedVocab), 1)
			if err := m.SetExpertPolicy(drop); err != nil {
				t.Fatal(err)
			}
			for _, s := range m.experts.layers {
				order, pinned := slotOrder(cfg.Plan.layer(s.layer), c.Experts, s.slots)
				if !slices.Equal(s.slotExpert, order) || !s.pinned[0] || (pinned < 2 && s.pinned[1]) {
					t.Fatalf("layer %d after reset: slots %v pinned %v, want %v", s.layer, s.slotExpert, s.pinned, order)
				}
			}
			if s := m.experts.Stats(); s.Tokens != 0 || s.Loads != 0 || s.BytesRead != 0 {
				t.Fatalf("counters after reset: %+v", s)
			}
			got := runPrompt(t, m, ids, 1)
			if !slices.Equal(got, want) {
				t.Fatalf("after reset logits differ from a fresh model (max |diff| %g)", maxAbsDiff(got, want))
			}
			if s := m.experts.Stats(); s.Loads != wantStats.Loads || s.Dropped != wantStats.Dropped {
				t.Fatalf("after reset %+v, fresh %+v", s, wantStats)
			}
		})
	})
}

type traceRecord struct {
	seq, pos, forward  uint32
	layer, pass, row   uint8
	flags, resid, kept uint8
	rows               uint16
	ids                []uint8
	weights            []float32
}

func readTrace(t *mlxtest.T, path string, topK int) (header []byte, recs []traceRecord) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data[:4]) != routeTraceMagic {
		t.Fatalf("trace magic %q", data[:4])
	}
	hsize := int(binary.LittleEndian.Uint16(data[6:]))
	rsize := int(binary.LittleEndian.Uint16(data[8:]))
	if rsize != routeTraceRecordSize(topK) || (len(data)-hsize)%rsize != 0 {
		t.Fatalf("trace sizes: header %d record %d file %d", hsize, rsize, len(data))
	}
	for off := hsize; off < len(data); off += rsize {
		b := data[off : off+rsize]
		r := traceRecord{
			seq: binary.LittleEndian.Uint32(b), pos: binary.LittleEndian.Uint32(b[4:]), forward: binary.LittleEndian.Uint32(b[8:]),
			layer: b[12], pass: b[13], row: b[14], flags: b[15], resid: b[16], kept: b[17], rows: binary.LittleEndian.Uint16(b[18:]),
		}
		for j := range topK {
			r.ids = append(r.ids, b[20+j])
			r.weights = append(r.weights, math.Float32frombits(binary.LittleEndian.Uint32(b[20+topK+4*j:])))
		}
		recs = append(recs, r)
	}
	return data[:hsize], recs
}

func TestExpertCacheRouteTrace(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 19)
			path := filepath.Join(dir, "trace.bin")
			cfg := thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdMass, Tau: 0.3})
			cfg.RouteTrace = path
			m := f.cached(t, cfg)
			type visit struct {
				layer, pass int
				ids         []int
				weights     []float64
			}
			var visits []visit
			m.experts.hook = func(ev routeEvent) {
				sel := ev.selection.AsType(mlx.DTypeFloat32).Floats()
				lg := ev.logits.AsType(mlx.DTypeFloat32).Floats()
				e := c.Experts
				for row := range ev.selection.Dim(0) {
					ids, w := cpuRoute(sel[row*e:(row+1)*e], lg[row*e:(row+1)*e], c.TopK, c.RouteScale)
					visits = append(visits, visit{ev.layer, ev.pass, ids, w})
				}
			}
			runPrompt(t, m, tinyPrompt, 5)
			second := []int32{4, 8, 15, 16}
			runPrompt(t, m, second, 2)
			m.experts.Close()
			header, recs := readTrace(t, path, c.TopK)
			if want := (len(tinyPrompt) + len(second)) * len(m.plan); len(recs) != want {
				t.Fatalf("%d trace records, want %d", len(recs), want)
			}
			if int(binary.LittleEndian.Uint16(header[14:])) != c.NumLayers || int(binary.LittleEndian.Uint16(header[16:])) != c.Loop.Passes {
				t.Fatalf("trace header %v", header)
			}
			var dropped uint64
			var droppedMass float64
			for i, r := range recs {
				v := visits[i]
				if int(r.layer) != v.layer || int(r.pass) != v.pass {
					t.Fatalf("record %d: layer %d pass %d, hook %d %d", i, r.layer, r.pass, v.layer, v.pass)
				}
				var sum float64
				got := make([]int, c.TopK)
				for j := range c.TopK {
					got[j] = int(r.ids[j])
					sum += float64(r.weights[j])
					if j > 0 && r.weights[j] > r.weights[j-1] {
						t.Fatalf("record %d: weights not heaviest first: %v", i, r.weights)
					}
					if r.kept&(1<<j) == 0 {
						dropped++
						droppedMass += float64(r.weights[j])
					}
					if r.resid&(1<<j) != 0 && r.kept&(1<<j) == 0 {
						t.Fatalf("record %d: a resident route was dropped", i)
					}
				}
				want := slices.Clone(v.ids)
				slices.Sort(want)
				slices.Sort(got)
				if !slices.Equal(got, want) || math.Abs(sum-1) > 1e-5 {
					t.Fatalf("record %d: ids %v (want %v), weight sum %g", i, r.ids, v.ids, sum)
				}
				if r.flags>>1 != uint8(expertModeThreshold) {
					t.Fatalf("record %d: flags %b", i, r.flags)
				}
			}
			// Positions and sequences: the first prompt is seq 0, the second seq 1.
			first := recs[0]
			if first.seq != 0 || first.pos != 0 || first.rows != 5 {
				t.Fatalf("first record %+v", first)
			}
			last := recs[len(recs)-1]
			if last.seq != 1 || last.pos != uint32(len(second)-1) || last.rows != 1 {
				t.Fatalf("last record %+v", last)
			}
			s := m.experts.Stats()
			if s.Dropped != dropped || math.Abs(s.DroppedMass-droppedMass) > 1e-4*max(1, droppedMass) || dropped == 0 {
				t.Fatalf("trace dropped %d (%g), stats %d (%g)", dropped, droppedMass, s.Dropped, s.DroppedMass)
			}
		})
	})
}

// The offline simulator in runs/trace_tools.py replays a decode trace with
// the runner's LRU refill and threshold rules, so with the same slots and
// policy it reproduces the cache's reads and drops exactly. The other
// analyses must run on the trace.
func TestRouteTraceToolsReplay(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}
	tools, err := filepath.Abs(filepath.Join("..", "..", "..", "runs", "trace_tools.py"))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 23)
			r := rand.New(rand.NewPCG(24, 1))
			for _, tc := range []struct {
				mode   expertMode
				policy thresholdPolicy
				spec   string
			}{
				{expertModeExact, thresholdPolicy{}, "exact"},
				{expertModeThreshold, thresholdPolicy{Rule: thresholdMass, Tau: 0.3}, "mass:0.3"},
				{expertModeThreshold, thresholdPolicy{Rule: thresholdWeight, Tau: 0.4}, "weight:0.4"},
				{expertModeThreshold, thresholdPolicy{Rule: thresholdRank, Tau: 1}, "rank:1"},
			} {
				path := filepath.Join(dir, tc.spec+".bin")
				cfg := thresholdConfig(f, 3, tc.policy)
				cfg.Mode, cfg.RouteTrace = tc.mode, path
				m := f.cached(t, cfg)
				for range 2 {
					// Decode steps only (one-token prefill), two sequences.
					runPrompt(t, m, randomPrompt(r, 40, c.UnpaddedVocab), 1)
				}
				s := m.experts.Stats()
				m.experts.Close()
				out := filepath.Join(dir, tc.spec+".json")
				cmd := exec.Command(python, "-I", tools, "simulate", path, "--slots", "3", "--policies", tc.spec, "--json", out)
				if b, err := cmd.CombinedOutput(); err != nil {
					t.Fatalf("%s: %v\n%s", tools, err, b)
				}
				var row struct {
					Fetched float64 `json:"fetched_per_token"`
					Dropped float64 `json:"dropped_per_token"`
					Mass    float64 `json:"dropped_mass_per_token"`
					Hit     float64 `json:"hit_rate"`
					Tokens  float64 `json:"decode_tokens"`
				}
				data, err := os.ReadFile(out)
				if err != nil {
					t.Fatal(err)
				}
				if err := json.Unmarshal(data, &row); err != nil {
					t.Fatal(err)
				}
				fetched, dropped := math.Round(row.Fetched*row.Tokens), math.Round(row.Dropped*row.Tokens)
				t.Logf("%s: runner loads %d dropped %d hit %.3f; simulator %.0f %.0f %.3f", tc.spec, s.Loads, s.Dropped, s.HitRate(), fetched, dropped, row.Hit)
				if row.Tokens != float64(s.Tokens) || fetched != float64(s.Loads) || dropped != float64(s.Dropped) ||
					math.Abs(row.Mass*row.Tokens-s.DroppedMass) > 1e-3 || math.Abs(row.Hit-s.HitRate()) > 1e-9 {
					t.Fatalf("%s: simulator %+v, runner %+v", tc.spec, row, s)
				}
				if tc.spec == "mass:0.3" {
					for _, command := range []string{"all", "plan"} {
						args := []string{"-I", tools, command, path}
						if command == "plan" {
							args = append(args, "--budget-mb", "0.1", "--out", filepath.Join(dir, "plan.json"))
						}
						if b, err := exec.Command(python, args...).CombinedOutput(); err != nil {
							t.Fatalf("%s %s: %v\n%s", tools, command, err, b)
						} else {
							t.Logf("%s %s:\n%s", tools, command, b)
						}
					}
					if _, err := readExpertPlan(filepath.Join(dir, "plan.json")); err != nil {
						t.Fatalf("plan written by trace_tools.py: %v", err)
					}
					sweep := exec.Command(python, "-I", tools, "simulate", path, "--budget-mb", "0.08,0.15", "--plan", filepath.Join(dir, "plan.json"),
						"--init", "ids,mass", "--refill", "lru,lfu,static", "--calib", path)
					if b, err := sweep.CombinedOutput(); err != nil {
						t.Fatalf("simulate sweep: %v\n%s", err, b)
					} else {
						t.Logf("simulate sweep:\n%s", b)
					}
				}
			}
		})
	})
}

func TestVisitTaus(t *testing.T) {
	v, err := parseVisitTaus("v6-8=0.12+v10=0.05")
	if err != nil {
		t.Fatal(err)
	}
	p := thresholdPolicy{Rule: thresholdWeight, Tau: 0.08, Visits: v}
	for visit, want := range map[int]float64{0: 0.08, 6: 0.12, 8: 0.12, 9: 0.08, 10: 0.05, 47: 0.08} {
		if got := p.at(visit).Tau; got != want {
			t.Errorf("visit %d: tau %g, want %g", visit, got, want)
		}
	}
	if s := p.String(); s != "weight:0.08+v6-8=0.12+v10=0.05" {
		t.Errorf("String %q", s)
	}
	pol, err := ParseExpertPolicy("weight:0.08+v6-8=0.12+v10=0.05")
	if err != nil || pol.String() != "threshold:weight:0.08+v6-8=0.12+v10=0.05" {
		t.Fatalf("ParseExpertPolicy: %v, %v", pol, err)
	}
	for _, bad := range []string{"v3", "v5-2=0.1", "v1=-1", "va=0.1"} {
		if _, err := parseVisitTaus(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	if _, err := ParseExpertPolicy("exact+v1=0.1"); err == nil {
		t.Error("per-visit taus accepted on exact")
	}
}
