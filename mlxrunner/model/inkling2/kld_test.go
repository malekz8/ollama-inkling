package inkling2

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	modeltypes "github.com/ollama/ollama/types/model"
)

// tinyTokenizer is a byte-level BPE without merges over a few characters,
// so every id is below the tiny model's vocabulary.
func tinyTokenizer() []byte {
	vocab := map[string]int{}
	chars := []rune("abcdefghijklmnopqrstuvwxyz0123456789.,=+")
	chars = append(chars, 'Ġ', 'Ċ') // byte-level space and newline
	for i, r := range chars {
		vocab[string(r)] = i
	}
	data, _ := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"added_tokens":  []any{},
	})
	return data
}

// writeTinyManifest stores the tiny oQ checkpoint as an imported model in
// the store at OLLAMA_MODELS: one blob per weight with its ".scale" and
// ".bias" companions, plus config.json and the tokenizer files.
func writeTinyManifest(t *mlxtest.T, dir string, c textConfig, quantized map[string]*mlx.Array, name string) {
	t.Helper()
	groups := map[string]map[string]*mlx.Array{}
	for n, a := range quantized {
		base, blobName := n, n
		if b, ok := strings.CutSuffix(n, "_scale"); ok {
			base, blobName = b, b+".scale"
		} else if b, ok := strings.CutSuffix(n, "_qbias"); ok {
			base, blobName = b, b+".bias"
		}
		if groups[base] == nil {
			groups[base] = map[string]*mlx.Array{}
		}
		groups[base][blobName] = a
	}
	var layers []manifest.Layer
	i := 0
	for base, arrays := range groups {
		path := filepath.Join(dir, fmt.Sprintf("blob%d.safetensors", i))
		i++
		if err := mlx.SaveSafetensors(path, arrays); err != nil {
			t.Fatal(err)
		}
		layer, err := manifest.NewLayerFromFile(path, manifest.MediaTypeImageTensor)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = base
		layers = append(layers, layer)
	}
	config, _ := json.Marshal(map[string]any{"architectures": []string{"Inkling2LoopForConditionalGeneration"}, "text_config": c})
	for file, data := range map[string][]byte{"config.json": config, "tokenizer.json": tinyTokenizer(), "tokenizer_config.json": []byte("{}")} {
		layer, err := manifest.NewLayer(bytes.NewReader(data), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = file
		layers = append(layers, layer)
	}
	cfgLayer, err := manifest.NewLayer(strings.NewReader(`{"model_format":"safetensors"}`), manifest.MediaTypeImageConfig)
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifest(modeltypes.ParseName(name), cfgLayer, layers); err != nil {
		t.Fatal(err)
	}
}

// TestTeacherForcedKLD runs the KLD tool's engine end to end on the tiny
// model stored as a manifest: load through model.Open / model.New /
// LoadManifestTensors, the exact reference, then policies.
func TestTeacherForcedKLD(t *testing.T) {
	store := t.TempDir()
	t.Setenv("OLLAMA_MODELS", store)
	t.Setenv("HOME", t.TempDir())
	t.Setenv(envExpertPlan, "")
	t.Setenv(envExpertMode, "exact")
	trace := filepath.Join(t.TempDir(), "trace.bin")
	t.Setenv(envRouteTrace, trace)
	t.Setenv(envExpertBudget, "") // set below, restored after the test
	// Without promotions fast:drop routes as threshold weight:1.
	t.Setenv(envExpertPromote, "0")
	fixtureDir, blobDir, ref := t.TempDir(), t.TempDir(), filepath.Join(t.TempDir(), "ref.bin")
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, fixtureDir, c, 21)
			var budget int64
			for _, b := range f.perExpert {
				budget += 3 * b
			}
			os.Setenv(envExpertBudget, strconv.FormatFloat(float64(budget)/1e6, 'f', -1, 64))
			writeTinyManifest(t, blobDir, c, f.quantized, "tiny-inkling:test")

			tf, err := OpenTeacherForced("tiny-inkling:test")
			if err != nil {
				t.Fatal(err)
			}
			if tf.FixedBytes() <= 0 || tf.KVBytes(64) <= 0 || tf.BudgetBytes() <= 0 {
				t.Fatalf("estimates: fixed %d kv %d budget %d", tf.FixedBytes(), tf.KVBytes(64), tf.BudgetBytes())
			}
			if err := tf.Load(); err != nil {
				t.Fatal(err)
			}
			defer tf.Close()

			text := "def add a, b\n    return a + b\n%%%\nthe sum of 12 and 30 is 42.\nhello, how are you\n"
			var docs [][]int32
			for _, d := range SplitDocuments(text) {
				ids := tf.Tokenizer().Encode(d, false)
				for _, id := range ids {
					if id < 0 || int(id) >= c.UnpaddedVocab {
						t.Fatalf("token %d out of the tiny vocabulary", id)
					}
				}
				docs = append(docs, ids)
			}
			if len(docs) != 2 || len(docs[0]) < 20 {
				t.Fatalf("documents %v", docs)
			}
			var policies []ExpertPolicy
			for _, spec := range []string{"exact", "weight:0", "weight:1", "fast:drop", "mass:0.3", "rank:1:renorm"} {
				p, err := ParseExpertPolicy(spec)
				if err != nil {
					t.Fatal(err)
				}
				policies = append(policies, p)
			}
			opts := TeacherForcedOptions{Docs: docs, Context: 24, Prefill: 2, TopK: 16, RefPath: ref, Policies: policies}
			results := map[string]PolicyResult{}
			var order []string
			emit := func(r PolicyResult) error {
				key := r.Policy
				if r.Reference {
					key = "reference"
				}
				results[key] = r
				order = append(order, key)
				line, _ := json.Marshal(r)
				t.Logf("%s", line)
				return nil
			}
			if err := tf.Run(opts, emit); err != nil {
				t.Fatal(err)
			}
			if order[0] != "reference" || len(order) != 1+len(policies) {
				t.Fatalf("results %v", order)
			}
			refRes := results["reference"]
			if refRes.Positions != opts.positions() || refRes.RefTailMass <= 0 || refRes.NLLExact <= 0 || refRes.Fetched == 0 {
				t.Fatalf("reference %+v", refRes)
			}
			for _, key := range []string{"exact", "threshold:weight:0"} {
				r := results[key]
				if r.KLDMax != 0 || r.Top1Agree != 1 || r.NLLDelta != 0 || r.Dropped != 0 {
					t.Fatalf("%s is not exact: %+v", key, r)
				}
			}
			drop, fast := results["threshold:weight:1"], results["fast:drop"]
			if drop.KLDMean <= 0 || drop.Fetched != 0 || drop.Dropped == 0 || drop.KLDMean != fast.KLDMean || drop.Top1Agree != fast.Top1Agree {
				t.Fatalf("weight:1 %+v vs fast:drop %+v", drop, fast)
			}
			mass := results["threshold:mass:0.3"]
			if mass.KLDMean <= 0 || mass.KLDMean >= drop.KLDMean || mass.Fetched <= 0 || mass.Fetched >= refRes.Fetched {
				t.Fatalf("mass:0.3 %+v (drop %+v, exact %+v)", mass, drop, refRes)
			}
			for _, r := range results {
				if math.IsNaN(r.KLDMean) || r.KLDP50 > r.KLDP95 || r.KLDP95 > r.KLDMax {
					t.Fatalf("bad quantiles %+v", r)
				}
			}

			// A second run reuses the reference file.
			results, order = map[string]PolicyResult{}, nil
			opts.Policies = policies[4:5]
			if err := tf.Run(opts, emit); err != nil {
				t.Fatal(err)
			}
			if len(order) != 1 || results["threshold:mass:0.3"].KLDMean != mass.KLDMean {
				t.Fatalf("rerun %v: %+v vs %+v", order, results["threshold:mass:0.3"], mass)
			}
			// Each policy once per prefetch setting: identical KLD and fetches.
			var settings []PrefetchSetting
			for _, spec := range []string{"off", "router:3", "both:3:2"} {
				p, err := ParsePrefetchSetting(spec, 0, 0)
				if err != nil {
					t.Fatal(err)
				}
				settings = append(settings, p)
			}
			var runs []PolicyResult
			opts.Policies, opts.Prefetch = []ExpertPolicy{policies[0], policies[4]}, settings
			if err := tf.Run(opts, func(r PolicyResult) error {
				runs = append(runs, r)
				line, _ := json.Marshal(r)
				t.Logf("%s", line)
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if len(runs) != 6 {
				t.Fatalf("%d prefetch runs, want 6", len(runs))
			}
			for i, r := range runs {
				first := runs[i/3*3]
				if r.Prefetch != settings[i%3].String() || r.KLDMean != first.KLDMean || r.KLDMax != first.KLDMax || r.Fetched != first.Fetched || r.Dropped != first.Dropped {
					t.Fatalf("run %d (%s %s) differs from prefetch off: %+v vs %+v", i, r.Policy, r.Prefetch, r, first)
				}
				if (i%3 == 0) != (r.PrefetchReads == 0) || (i%3 != 0 && (r.RecallPrefetch <= 0 || r.StagedHits+r.InflightHits+r.Takeovers <= 0)) {
					t.Fatalf("run %d prefetch counters: %+v", i, r)
				}
				if r.Policy == "exact" && r.KLDMax != 0 {
					t.Fatalf("exact with prefetch %s is not exact: %+v", r.Prefetch, r)
				}
			}
			tf.Close()
			if info, err := os.Stat(trace); err != nil || info.Size() == 0 {
				t.Fatalf("route trace: %v %v", info, err)
			}
		})
	})
}
