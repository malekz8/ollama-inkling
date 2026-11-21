package inkling2

import (
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlxrunner/cache"
)

// Age-tiered KV for the global (full-attention) layer visits. Off unless
// OLLAMA_INKLING_KV=tiered; local layers keep their bf16 1024-token window.
const (
	envKV       = "OLLAMA_INKLING_KV"        // bf16 (default) | tiered
	envKVRecent = "OLLAMA_INKLING_KV_RECENT" // newest tokens kept bf16 (256)
	envKVQ8     = "OLLAMA_INKLING_KV_Q8"     // 8-bit up to this age (4096)
	envKVQ4     = "OLLAMA_INKLING_KV_Q4"     // 4-bit up to this age (12288)
	envKVFloor  = "OLLAMA_INKLING_KV_FLOOR"  // bits of older tokens: 4 or 3 (4)
	envKVBlock  = "OLLAMA_INKLING_KV_BLOCK"  // demotion block in tokens (64)
	envKVGroup  = "OLLAMA_INKLING_KV_GROUP"  // quantization group along head_dim (64)
)

// loadKVTiers reads the tier settings from the environment; nil means bf16.
func loadKVTiers() (*cache.TierConfig, error) {
	mode := strings.ToLower(strings.TrimSpace(os.Getenv(envKV)))
	switch mode {
	case "", "bf16", "off":
		return nil, nil
	case "tiered":
	default:
		return nil, fmt.Errorf("%s=%q: want bf16 or tiered", envKV, mode)
	}
	cfg, err := kvTierSettings()
	if err != nil {
		return nil, err
	}
	return &cfg, nil
}

// kvTierSettings reads the OLLAMA_INKLING_KV_* thresholds over the defaults.
func kvTierSettings() (cache.TierConfig, error) {
	cfg := cache.DefaultTierConfig()
	for _, f := range []struct {
		env string
		dst *int
	}{{envKVRecent, &cfg.Recent}, {envKVQ8, &cfg.Q8}, {envKVQ4, &cfg.Q4}, {envKVFloor, &cfg.FloorBits}, {envKVBlock, &cfg.Block}, {envKVGroup, &cfg.GroupSize}} {
		s := strings.TrimSpace(os.Getenv(f.env))
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return cfg, fmt.Errorf("%s=%q: %w", f.env, s, err)
		}
		*f.dst = n
	}
	return cfg, cfg.Validate(0)
}

// SetKVTiers switches the caches NewCaches makes for the global layers:
// nil for bf16 KVCache, else tiered. Existing caches are unaffected.
func (m *targetModel) SetKVTiers(cfg *cache.TierConfig) error {
	if cfg != nil {
		if err := cfg.Validate(m.config.HeadDim); err != nil {
			return err
		}
		c := *cfg
		cfg = &c
	}
	m.kvTiers = cfg
	return nil
}

// KVTiers returns the tier settings of new caches (nil: bf16).
func (m *targetModel) KVTiers() *cache.TierConfig { return m.kvTiers }

// globalKVVisits counts the plan's full-attention visits (8 for
// Inkling-2-Mini: layer 5, layers 11 and 17 once per loop pass, layer 23).
func (m *targetModel) globalKVVisits() int {
	n := 0
	for _, v := range m.plan {
		if !slices.Contains(m.config.LocalLayers, v.layer) {
			n++
		}
	}
	return n
}

// KVTierUsage sums the tiered global caches of one request: tokens and bytes
// per precision (16 = bf16). Empty for bf16 caches.
func KVTierUsage(caches []cache.Cache) map[int]cache.TierUsage {
	out := map[int]cache.TierUsage{}
	for _, c := range caches {
		t, ok := c.(*cache.TieredKVCache)
		if !ok {
			continue
		}
		for bits, u := range t.TierBytes() {
			s := out[bits]
			s.Tokens += u.Tokens
			s.Bytes += u.Bytes
			out[bits] = s
		}
	}
	return out
}

// FormatKVTierUsage renders a usage map as "bf16 1.2 MB (300 tok), q8 ...".
func FormatKVTierUsage(u map[int]cache.TierUsage) string {
	var parts []string
	for _, bits := range []int{16, 8, 6, 5, 4, 3, 2} {
		x, ok := u[bits]
		if !ok {
			continue
		}
		name := "bf16"
		if bits < 16 {
			name = fmt.Sprintf("q%d", bits)
		}
		parts = append(parts, fmt.Sprintf("%s %.1f MB (%d tok)", name, float64(x.Bytes)/1e6, x.Tokens))
	}
	if len(parts) == 0 {
		return "none"
	}
	return strings.Join(parts, ", ")
}

// firstTieredOffset is the offset of a forward's first tiered cache, -1 if
// none (bf16, or a batched view).
func firstTieredOffset(caches []cache.Layer) int {
	for _, l := range caches {
		if t, ok := l.(*cache.TieredKVCache); ok {
			return t.Offset()
		}
	}
	return -1
}

// logKVTiers logs the tier sizes of a request's caches each time its first
// tiered cache crosses a multiple of 4096 tokens.
func (m *targetModel) logKVTiers(caches []cache.Layer, before int) {
	now := firstTieredOffset(caches)
	if now < 0 || now/4096 == before/4096 {
		return
	}
	var owned []cache.Cache
	for _, l := range caches {
		if c, ok := l.(*cache.TieredKVCache); ok {
			owned = append(owned, c)
		}
	}
	slog.Info("inkling tiered KV", "tokens", now, "global_caches", len(owned), "tiers", FormatKVTierUsage(KVTierUsage(owned)))
}
