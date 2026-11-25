package inkling2

import (
	"strings"

	"github.com/ollama/ollama/manifest"
)

// ResidentBytes is what an oQ manifest occupies in memory when the SSD expert
// cache is on: every tensor except the expert banks (read from the blobs into
// a fixed slot budget) and the vision tower (oQ loads are text only), plus
// the slot budget, the prefetch pool and the MLX buffer-cache cap. ok is
// false when the manifest is not oQ or the cache would be off; the caller
// then keeps its own estimate (all tensors). The scheduler compares this with
// free GPU memory before it starts a runner, so without it a checkpoint whose
// files exceed free memory (oQ4e, 16 GB) is refused although it runs in ~5 GB.
func ResidentBytes(m *manifest.Manifest) (int64, bool) {
	layers := m.TensorLayers()
	oq, _ := oqManifestLayout(layers)
	if !oq {
		return 0, false
	}
	params, err := readModelParams(m)
	if err != nil {
		return 0, false
	}
	cfg, enabled, err := loadExpertCacheConfig(params)
	if err != nil || !enabled {
		return 0, false
	}
	ssdEmbed, _ := embedFromSSD()
	embed := map[string]bool{}
	if ssdEmbed {
		for _, n := range embedTensorNames() {
			embed[n] = true
		}
	}
	var resident int64
	for _, layer := range layers {
		if strings.HasPrefix(layer.Name, oqVisionPrefix) || isOQExpertTensor(layer.Name) || embed[layer.Name] {
			continue
		}
		resident += layer.Size
	}
	return resident + cfg.BudgetBytes + cfg.Prefetch.PoolBytes + int64(mlxCacheLimitMB())<<20, true
}

// isOQExpertTensor matches the routed expert banks and their companions
// ("model.layers.N.mlp.experts.w13.weight", "....global_scale").
func isOQExpertTensor(name string) bool {
	return strings.HasPrefix(name, oqPrefix+"layers.") && strings.Contains(name, ".mlp.experts.")
}
