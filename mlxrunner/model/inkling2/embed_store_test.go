package inkling2

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The SSD embedding reads the rows a forward needs from the blob and gives
// logits bit-identical to the resident table, through prefill and decode,
// with repeated tokens, and with rows evicted from its host LRU.
func TestSSDEmbeddingBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 53)
			// Put the embedding into its own blob under the stored names.
			names := embedTensorNames()
			path := filepath.Join(dir, "embed.safetensors")
			arrays := map[string]*mlx.Array{
				names[0]: f.quantized["model.embed.weight"],
				names[1]: f.quantized["model.embed.weight_scale"],
				names[2]: f.quantized["model.embed.weight_qbias"],
			}
			for n, a := range arrays {
				if a == nil {
					t.Fatalf("fixture has no %s", n)
				}
			}
			if err := mlx.SaveSafetensors(path, arrays); err != nil {
				t.Fatal(err)
			}
			blobs := map[string]string{}
			for k, v := range f.blobs {
				blobs[k] = v
			}
			blobs[names[0]] = path

			cfg := f.config(expertModeExact, 3)
			resident := f.cached(t, cfg)
			ssd := newTinyModel(t, c)
			if err := ssd.enableExpertCache(cfg, f.blobs); err != nil {
				t.Fatal(err)
			}
			if err := ssd.enableSSDEmbedding(blobs); err != nil {
				t.Fatal(err)
			}
			rest := map[string]*mlx.Array{}
			for k, v := range f.rest {
				if k != "model.embed.weight" && k != "model.embed.weight_scale" && k != "model.embed.weight_qbias" {
					rest[k] = v
				}
			}
			if err := ssd.LoadWeights(rest); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { ssd.experts.Close(); ssd.ssdEmbed.Close() })
			if _, ok := ssd.Embed.(*ssdEmbedding); !ok {
				t.Fatalf("embedding is %T, want the SSD reader", ssd.Embed)
			}
			if !slices.Contains(ssd.SkippedTensorNames(), names[0]) {
				t.Fatal("the embedding is not skipped at load")
			}
			for _, p := range prefetchPrompts(c) {
				want := runPrompt(t, resident, p.ids, p.prefill)
				got := runPrompt(t, ssd, p.ids, p.prefill)
				if !slices.Equal(got, want) {
					t.Fatalf("SSD embedding logits differ (max |diff| %g)", maxAbsDiff(got, want))
				}
			}
			reads := ssd.ssdEmbed.reads
			if reads == 0 || reads > c.VocabSize {
				t.Fatalf("%d row reads", reads)
			}
			// Repeated tokens come from the LRU.
			ids := []int32{5, 5, 7, 5, 7}
			runPrompt(t, ssd, ids, 2)
			if ssd.ssdEmbed.reads > reads+2 {
				t.Fatalf("repeated tokens read %d rows", ssd.ssdEmbed.reads-reads)
			}
			// A full LRU evicts, and evicted rows read again give the same rows.
			ssd.ssdEmbed.mu.Lock()
			for ssd.ssdEmbed.lru.Len() > 1 {
				old := ssd.ssdEmbed.lru.Remove(ssd.ssdEmbed.lru.Back()).(*embedRow)
				delete(ssd.ssdEmbed.rows, old.id)
			}
			ssd.ssdEmbed.mu.Unlock()
			p := prefetchPrompts(c)[0]
			if got, want := runPrompt(t, ssd, p.ids, p.prefill), runPrompt(t, resident, p.ids, p.prefill); !slices.Equal(got, want) {
				t.Fatal("logits differ after the row cache was emptied")
			}
		})
	})
}

func TestEmbedSetting(t *testing.T) {
	for v, want := range map[string]bool{"": true, "ssd": true, "RAM": false} {
		t.Setenv(envEmbed, v)
		if got, err := embedFromSSD(); err != nil || got != want {
			t.Errorf("%q: %v %v", v, got, err)
		}
	}
	t.Setenv(envEmbed, "disk")
	if _, err := embedFromSSD(); err == nil {
		t.Error("disk accepted")
	}
}
