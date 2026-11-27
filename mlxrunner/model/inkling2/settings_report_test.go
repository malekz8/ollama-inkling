package inkling2

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// allSettingEnvs is every OLLAMA_INKLING_* variable the runner reads
// (OLLAMA_INKLING_TEST_MODEL is for tests only).
var allSettingEnvs = []string{
	envExpertBudget, envExpertMode, envExpertPlan, envThresholdRule, envThreshold, envThresholdRenorm,
	envFastPolicy, envExpertFastTokens, envExpertReaders, envExpertPromote, envNVFP4,
	envDraftTau, envDraftRough,
	envPrefetch, envPrefetchN, envPrefetchDepth, envPrefetchMB, envPrefetchCooc,
	envKV, envKVRecent, envKVQ8, envKVQ4, envKVFloor, envKVBlock, envKVGroup, envKVPin, envKVPinMax,
	envThinkBias, envThinkMarkers, envLoopPasses, envLoopCD, envDirectSlots, envOverlap, envAttnShort, envReadChunkKB, envDraftShare, envNVFP4QMV, envDecodeTile, envThresholdVisits, envEmbed, envMLXCacheMB, envPrefillScratch,
	envRouteLog, envRouteLogEvery, envRouteTrace, envExpertEvents, envMemLog, envFuse,
}

func clearSettingEnvs(t *testing.T) {
	t.Helper()
	for _, e := range allSettingEnvs {
		t.Setenv(e, "")
	}
	t.Setenv("HOME", t.TempDir()) // no ~/.ollama/inkling/plan.json
}

func byName(ss []api.InklingSetting) map[string]api.InklingSetting {
	m := map[string]api.InklingSetting{}
	for _, s := range ss {
		m[s.Name] = s
	}
	return m
}

func TestSettingsDefaults(t *testing.T) {
	clearSettingEnvs(t)
	ss := Settings(nil)
	m := byName(ss)
	if len(m) != len(ss) {
		t.Fatalf("duplicate names in %d settings", len(ss))
	}
	for _, e := range allSettingEnvs {
		s, ok := m[e]
		if !ok {
			t.Errorf("%s missing from the report", e)
			continue
		}
		if s.Source != "default" || s.Error != "" || s.Help == "" || s.Group == "" {
			t.Errorf("%s: %+v", e, s)
		}
		if s.Value != s.Default {
			t.Errorf("%s: value %q, default %q", e, s.Value, s.Default)
		}
	}
	if len(ss) != len(allSettingEnvs) {
		t.Errorf("%d settings reported, %d known", len(ss), len(allSettingEnvs))
	}
	if got := m[envThreshold].Value; got != "0.08" {
		t.Errorf("threshold default %q, want 0.08", got)
	}
	if got := m[envExpertMode].Unused; got == "" {
		t.Errorf("expert mode with no budget should be unused")
	}
}

func TestSettingsFromEnvAndModel(t *testing.T) {
	clearSettingEnvs(t)
	t.Setenv(envExpertBudget, "2750")
	t.Setenv(envKV, "tiered")
	t.Setenv(envThreshold, "0.1")
	t.Setenv(envThinkBias, "off")
	m := byName(Settings(map[string]any{"expert_mode": "exact"}))

	check := func(name, value, source, unused string) {
		t.Helper()
		s := m[name]
		if s.Value != value || s.Source != source || (unused == "") != (s.Unused == "") || !strings.Contains(s.Unused, unused) || s.Error != "" {
			t.Errorf("%s: %+v; want value %q source %q unused %q", name, s, value, source, unused)
		}
	}
	check(envExpertBudget, "2750 MB", "env", "")
	check(envExpertMode, "exact", "model", "")
	check(envThreshold, "0.1", "env", "expert mode is exact")
	check(envFastPolicy, "substitute", "default", "expert mode is exact")
	check(envPrefetch, "router", "default", "")
	check(envKV, "tiered", "env", "")
	check(envKVQ8, "4096", "default", "")
	check(envKVPin, "system,user", "default", "")
	check(envThinkBias, "off", "env", "")
	check(envThinkMarkers, "paper+line", "default", "think bias is off")

	t.Setenv(envExpertMode, "fast")
	m = byName(Settings(map[string]any{"expert_mode": "exact"}))
	check(envExpertMode, "fast", "env", "")
	check(envPrefetchN, "8", "default", "expert mode is fast")
}

func TestSettingsErrors(t *testing.T) {
	clearSettingEnvs(t)
	t.Setenv(envExpertBudget, "2750")
	t.Setenv(envPrefetchN, "0")
	t.Setenv(envKV, "tiered")
	t.Setenv(envKVFloor, "x")
	t.Setenv(envThinkMarkers, "all")
	m := byName(Settings(nil))
	for _, name := range []string{envPrefetchN, envKVFloor, envThinkMarkers} {
		s := m[name]
		if s.Error == "" || s.Value != map[string]string{envPrefetchN: "0", envKVFloor: "x", envThinkMarkers: "all"}[name] {
			t.Errorf("%s: %+v; want the raw value and an error", name, s)
		}
	}
	if s := m[envExpertBudget]; s.Error != "" || s.Value != "2750 MB" {
		t.Errorf("budget: %+v", s)
	}
	if s := m[envThinkBias]; s.Error != "" {
		t.Errorf("think bias: %+v", s)
	}

	clearSettingEnvs(t)
	t.Setenv(envKV, "tiered")
	t.Setenv(envKVQ8, "100") // below KV_RECENT: Validate fails, not a parse error
	if s := byName(Settings(nil))[envKV]; s.Error == "" {
		t.Errorf("inconsistent tiers: %+v", s)
	}
	clearSettingEnvs(t)
	t.Setenv(envKVQ8, "100") // ignored under bf16
	if s := byName(Settings(nil))[envKV]; s.Error != "" {
		t.Errorf("bf16 should ignore tier thresholds: %+v", s)
	}
}
