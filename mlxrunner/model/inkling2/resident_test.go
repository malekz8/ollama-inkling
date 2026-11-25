package inkling2

import (
	"testing"

	"github.com/ollama/ollama/manifest"
)

func TestResidentBytesCountsBudgetNotBanks(t *testing.T) {
	t.Setenv(envExpertBudget, "")
	t.Setenv(envPrefetchMB, "")
	t.Setenv(envMLXCacheMB, "")
	tensor := func(name string, size int64) manifest.Layer {
		return manifest.Layer{MediaType: manifest.MediaTypeImageTensor, Name: name, Size: size}
	}
	m := &manifest.Manifest{Layers: []manifest.Layer{
		tensor(oqMarker, 1000),
		tensor("model.embed.weight", 2000),
		tensor("model.layers.0.mlp.experts.w13.weight", 9_000_000_000),
		tensor("model.layers.0.mlp.experts.w13.global_scale", 512),
		tensor("vision_tower.blocks.0.weight", 600_000_000),
	}}
	if _, ok := ResidentBytes(m); ok {
		t.Fatal("estimate without an expert budget (cache off)")
	}
	t.Setenv(envExpertBudget, "2750")
	t.Setenv(envEmbed, "ram")
	got, ok := ResidentBytes(m)
	want := int64(3000) + 2750e6 + 128e6 + 512<<20
	if !ok || got != want {
		t.Fatalf("ResidentBytes = %d, %v; want %d", got, ok, want)
	}
	// With the embedding on the SSD (the default) its table is not resident.
	t.Setenv(envEmbed, "")
	if got, ok := ResidentBytes(m); !ok || got != want-2000 {
		t.Fatalf("ResidentBytes with the SSD embedding = %d, %v; want %d", got, ok, want-2000)
	}
	plain := &manifest.Manifest{Layers: []manifest.Layer{tensor("model.embed_tokens.weight", 5)}}
	if _, ok := ResidentBytes(plain); ok {
		t.Fatal("estimate for a non-oQ manifest")
	}
}
