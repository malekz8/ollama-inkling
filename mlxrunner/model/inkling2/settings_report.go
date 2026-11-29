package inkling2

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// Settings reports every OLLAMA_INKLING_* setting as this process would apply
// it at the next model load. Values come from the runner's own parsers, so
// the report cannot drift from what a load does. params are the model's
// Modelfile parameters (nil when unknown); only expert_mode reads them.
func Settings(params map[string]any) []api.InklingSetting {
	var out []*api.InklingSetting // pointers: rows are amended after later rows are added
	add := func(group, env, value, def, help string) *api.InklingSetting {
		src := "default"
		if envSet(env) {
			src = "env"
		}
		out = append(out, &api.InklingSetting{Group: group, Name: env, Value: value, Default: def, Source: src, Help: help})
		return out[len(out)-1]
	}

	// --- SSD expert cache ---------------------------------------------------
	def := defaultExpertCacheConfig()
	cfg, enabled, cfgErr := loadExpertCacheConfig(params)
	// Experts rows: after a parse error the config is partial, so a set
	// variable shows its raw value and the failing one carries the error.
	expert := func(group, env, value, def, help string) *api.InklingSetting {
		if cfgErr != nil && envSet(env) {
			value = os.Getenv(env)
		}
		s := add(group, env, value, def, help)
		if cfgErr != nil && strings.Contains(cfgErr.Error(), env) {
			s.Error = cfgErr.Error()
		}
		return s
	}
	const ex, pf = "experts", "prefetch"
	off := func(s string) string {
		if s == "" {
			return "off"
		}
		return s
	}

	budget := expert(ex, envExpertBudget, "off", "off", "RAM for resident expert slots (MB); off loads every expert")
	if cfg.BudgetBytes > 0 {
		budget.Value = formatMB(cfg.BudgetBytes)
		if !envSet(envExpertBudget) {
			budget.Source = "plan"
		}
		if a := cfg.AutoBudget; a.on {
			// The runner picks it when it loads; this report runs elsewhere
			// and only shows what a load would pick now.
			// Leading number: what a load now would pick (launchers parse it).
			budget.Value = fmt.Sprintf("%s (auto %s-%s, chosen at each load from free memory; the runner log has the loaded value)", formatMB(cfg.BudgetBytes), formatMB(a.minB), formatMB(a.maxB))
		}
	}
	noCache := ""
	if !enabled {
		noCache = "the SSD expert cache is off (no budget)"
	}

	mode := expert(ex, envExpertMode, cfg.Mode.String(), "threshold", "threshold, exact or fast; overrides the tag's expert_mode")
	if _, ok := params[expertModeParameter].(string); ok && !envSet(envExpertMode) {
		mode.Source = "model"
	}
	if cfgErr != nil && strings.Contains(cfgErr.Error(), expertModeParameter) {
		mode.Error = cfgErr.Error()
	}
	mode.Unused = noCache

	planPath, planDefault := os.Getenv(envExpertPlan), "~/.ollama/inkling/plan.json"
	if planPath == "" {
		planPath = planDefault
	} else if home, err := os.UserHomeDir(); err == nil && strings.HasPrefix(planPath, home+string(filepath.Separator)) {
		planPath = "~" + planPath[len(home):]
	}
	planHelp := "per-layer slot plan (JSON); not found"
	if cfg.Plan != nil {
		planHelp = "per-layer slot plan (JSON); loaded"
	}
	expert(ex, envExpertPlan, planPath, planDefault, planHelp).Unused = noCache

	unless := func(reason string, cond bool) string {
		if noCache != "" {
			return noCache
		}
		if cond {
			return reason
		}
		return ""
	}
	notThreshold := unless("expert mode is "+cfg.Mode.String(), cfg.Mode != expertModeThreshold)
	expert(ex, envThresholdRule, cfg.Threshold.Rule.String(), def.Threshold.Rule.String(), "threshold rule: weight, mass or rank").Unused = notThreshold
	expert(ex, envThreshold, strconv.FormatFloat(cfg.Threshold.Tau, 'g', -1, 64), strconv.FormatFloat(def.Threshold.Tau, 'g', -1, 64),
		"read a missing expert at or above this routing weight (lower: more exact, slower)").Unused = notThreshold
	expert(ex, envThresholdRenorm, onOff(cfg.Threshold.Renorm), onOff(def.Threshold.Renorm), "1 rescales the kept weights of a token with dropped experts").Unused = notThreshold
	visits := strings.TrimPrefix(visitTausString(cfg.Threshold.Visits), "+")
	if visits == "" {
		visits = "none"
	}
	expert(ex, envThresholdVisits, visits, "none", "per-visit taus, e.g. v6-17=0.12+v18-23=0.05 (plan visits; others use the threshold)").Unused = notThreshold
	draftTau, draftRough := "off", strconv.FormatFloat(defaultDraftRough, 'g', -1, 64)
	if cfg.DraftRows.On {
		draftTau = strconv.FormatFloat(cfg.DraftRows.Tau, 'g', -1, 64)
		draftRough = strconv.FormatFloat(cfg.DraftRows.RoughMass, 'g', -1, 64)
	}
	expert(ex, envDraftTau, draftTau, strconv.FormatFloat(defaultDraftTau, 'g', -1, 64), "speculation: a draft row reads an expert no earlier row reads only at or above this weight (off: like row 0)").Unused = notThreshold
	expert(ex, envDraftRough, draftRough, strconv.FormatFloat(defaultDraftRough, 'g', -1, 64),
		"speculation: stop accepting at a draft row that drops more than this extra mass per visit").Unused = firstNonEmpty(notThreshold, unless("draft rows are off", !cfg.DraftRows.On))
	share := "off"
	if cfg.DraftRows.Share > 0 {
		share = strconv.FormatFloat(cfg.DraftRows.Share, 'g', -1, 64)
	}
	expert(ex, envDraftShare, share, "off", "speculation: a draft row adds a resident expert no earlier row uses only at or above this weight (cheaper verify gathers)").Unused = firstNonEmpty(notThreshold, unless("draft rows are off", !cfg.DraftRows.On))

	notFast := unless("expert mode is "+cfg.Mode.String(), cfg.Mode != expertModeFast)
	expert(ex, envFastPolicy, cfg.FastPolicy.String(), def.FastPolicy.String(), "fast mode, missing expert: substitute, drop or drop-renorm").Unused = notFast
	expert(ex, envExpertFastTokens, strconv.Itoa(cfg.FastTokens), strconv.Itoa(def.FastTokens), "fast mode: forwards of at most this many tokens use resident experts only").Unused = notFast

	expert(ex, envExpertReaders, strconv.Itoa(cfg.Readers), strconv.Itoa(def.Readers), "threads reading experts from the SSD").Unused = noCache
	expert(ex, envReadChunkKB, strconv.Itoa(cfg.ReadChunkKB), strconv.Itoa(def.ReadChunkKB), "on-demand expert reads split into jobs of this many KB across all readers (0: one reader per expert)").Unused = noCache
	expert(ex, envExpertPromote, strconv.Itoa(cfg.Promote), strconv.Itoa(def.Promote), "expert reads started per token").Unused = noCache

	noPrefetch := unless("expert mode is fast", cfg.Mode == expertModeFast)
	if noPrefetch == "" && cfg.Prefetch.Predictor == prefetchOff {
		noPrefetch = "prefetch is off"
	}
	expert(pf, envPrefetch, cfg.Prefetch.Predictor.String(), def.Prefetch.Predictor.String(), "preload the next visit's experts: off, router, cooc, both or tau (per-row, threshold-aware)").Unused = unless("expert mode is fast", cfg.Mode == expertModeFast)
	expert(pf, envPrefetchN, strconv.Itoa(cfg.Prefetch.N), strconv.Itoa(def.Prefetch.N), "experts preloaded per visit; unset: 8, or 4 for experts over 4 MB (oQ4e)").Unused = noPrefetch
	expert(pf, envPrefetchDepth, strconv.Itoa(cfg.Prefetch.Depth), strconv.Itoa(def.Prefetch.Depth), "visits ahead to predict").Unused = noPrefetch
	expert(pf, envPrefetchMB, formatMB(cfg.Prefetch.PoolBytes), formatMB(def.Prefetch.PoolBytes), "RAM for preloaded experts").Unused = noPrefetch
	coocUnused := noPrefetch
	if coocUnused == "" && cfg.Prefetch.Predictor == prefetchRouter {
		coocUnused = "prefetch is router"
	}
	expert(pf, envPrefetchCooc, off(cfg.Prefetch.CoocPath), "off", "co-occurrence warm start (runs/trace_tools.py cooc)").Unused = coocUnused

	// --- KV cache -----------------------------------------------------------
	const kv = "kv cache"
	tiers, tierErr := loadKVTiers()
	ts, tsErr := kvTierSettings()
	if tierErr == nil && tiers == nil {
		tsErr = nil // bf16 does not validate the tier thresholds
	}
	dt := cache.DefaultTierConfig()
	kvMode := add(kv, envKV, "bf16", "bf16", "bf16 or tiered (older tokens of the global layers stored at 8/4 bits)")
	if tiers != nil {
		kvMode.Value = "tiered"
	}
	notTiered := ""
	if tiers == nil {
		notTiered = "KV is bf16"
	}
	for _, f := range []struct {
		env       string
		val, dflt int
		help      string
	}{
		{envKVRecent, ts.Recent, dt.Recent, "newest tokens kept bf16"},
		{envKVQ8, ts.Q8, dt.Q8, "tokens younger than this are 8-bit"},
		{envKVQ4, ts.Q4, dt.Q4, "tokens younger than this are 4-bit; older ones use the floor"},
		{envKVFloor, ts.FloorBits, dt.FloorBits, "bits of the oldest tokens: 4, 3 or 2"},
		{envKVBlock, ts.Block, dt.Block, "demotion block (tokens)"},
		{envKVGroup, ts.GroupSize, dt.GroupSize, "quantization group along head_dim"},
	} {
		s := add(kv, f.env, strconv.Itoa(f.val), strconv.Itoa(f.dflt), f.help)
		s.Unused = notTiered
		if err := firstErr(tierErr, tsErr); err != nil && strings.Contains(err.Error(), f.env) {
			s.Value, s.Error = os.Getenv(f.env), err.Error()
		}
	}
	if tierErr != nil && strings.Contains(tierErr.Error(), envKV+"=") {
		kvMode.Value, kvMode.Error = os.Getenv(envKV), tierErr.Error()
	} else if tsErr != nil && !strings.Contains(tsErr.Error(), "OLLAMA_INKLING_KV_") {
		kvMode.Value, kvMode.Error = os.Getenv(envKV), tsErr.Error() // Validate: the thresholds disagree
	}

	pin, pinErr := KVPinFromEnv()
	pinRoles, pinMax := "none", strconv.Itoa(pin.Max)
	if pin.Enabled() {
		pinRoles, _, _ = strings.Cut(pin.String(), ":")
		pinRoles = strings.ReplaceAll(pinRoles, "+", ",")
	}
	p1 := add(kv, envKVPin, pinRoles, "system,user", "messages kept bf16: any of system, user, tool, or none")
	p2 := add(kv, envKVPinMax, pinMax, strconv.Itoa(DefaultKVPinMax), "pinned tokens per sequence before the oldest may be demoted (0: no cap)")
	p1.Unused, p2.Unused = notTiered, notTiered
	if pinErr != nil {
		if strings.Contains(pinErr.Error(), envKVPinMax) {
			p2.Value, p2.Error = os.Getenv(envKVPinMax), pinErr.Error()
		} else {
			p1.Value, p1.Error = os.Getenv(envKVPin), pinErr.Error()
		}
	}

	// --- NVFP4 experts (oQ4e) -------------------------------------------------
	weightOnly, nvErr := nvfp4WeightOnly()
	nvMode := nvfp4Act
	if weightOnly {
		nvMode = nvfp4Weight
	}
	nv := add(ex, envNVFP4, nvMode, nvfp4Act, nvfp4ModeHelp)
	if nvErr != nil {
		nv.Value, nv.Error = os.Getenv(envNVFP4), nvErr.Error()
	}

	ds := "on"
	if !cfg.DirectSlots {
		ds = "off"
	}
	expert(ex, envDirectSlots, ds, "on", "write read experts straight into the slot banks (same bytes, fewer copies)").Unused = noCache
	ov := "on"
	if !cfg.Overlap {
		ov = "off"
	}
	expert(ex, envOverlap, ov, "on", "run a visit's resident experts on the GPU while its missing ones are read (same result)").Unused = noCache
	emb, embErr := embedFromSSD()
	embVal := "ssd"
	if !emb {
		embVal = "ram"
	}
	es := expert(ex, envEmbed, embVal, "ssd", "token embedding rows read from the blob (ssd, frees ~460 MB for expert slots) or the table in RAM")
	es.Unused = noCache
	if embErr != nil {
		es.Value, es.Error = os.Getenv(envEmbed), embErr.Error()
	}

	// --- thinking -----------------------------------------------------------
	const th = "thinking"
	tb, tbErr := thinkBiasFromEnv()
	bias := add(th, envThinkBias, formatBias(tb.Bias), formatBias(DefaultThinkBias), "logit bias on hesitation words while thinking; off or 0 disables")
	markers := "paper+line"
	if !tb.LineStart {
		markers = "paper"
	}
	mk := add(th, envThinkMarkers, markers, "paper+line", "penalized words: paper, or paper+line (adds line-start Wait, Hmm, ...)")
	if tb.Bias == 0 {
		mk.Unused = "think bias is off"
	}
	if tbErr != nil {
		if strings.Contains(tbErr.Error(), envThinkMarkers) {
			mk.Value, mk.Error = os.Getenv(envThinkMarkers), tbErr.Error()
		} else {
			bias.Value, bias.Error = os.Getenv(envThinkBias), tbErr.Error()
		}
	}

	// --- loop decoding (loopcd.go) ------------------------------------------
	const lp = "loop"
	ls, lsErr := loopSettingsFromEnv()
	passes := "checkpoint"
	if ls.passes > 0 {
		passes = strconv.Itoa(ls.passes)
	}
	pr := add(lp, envLoopPasses, passes, "checkpoint", "core loop passes to run (2 skips 12 of 48 visits); fixed per load")
	om := add(lp, envLoopCD, strconv.FormatFloat(float64(ls.omega), 'g', -1, 32), "0", "LoopCD-Hidden strength before the coda; 0 is off, generation works near 0.2-0.3")
	if lsErr != nil {
		if strings.Contains(lsErr.Error(), envLoopPasses) {
			pr.Value, pr.Error = os.Getenv(envLoopPasses), lsErr.Error()
		} else {
			om.Value, om.Error = os.Getenv(envLoopCD), lsErr.Error()
		}
	}

	// --- kernels (fuse.go) ----------------------------------------------------
	fuseOn, fuseErr := fuseFromEnv()
	fz := add("kernels", envFuse, onOff(fuseOn), "on", "fused small elementwise kernels in the decode graph (bit-identical); off runs the unfused graph")
	if fuseErr != nil {
		fz.Value, fz.Error = os.Getenv(envFuse), fuseErr.Error()
	}
	nq, nqErr := nvfp4QMVFromEnv()
	nqs := add("kernels", envNVFP4QMV, onOff(nq), "off", "custom NVFP4 gather QMV for every small decode gather (not only 4-row verifies)")
	if nqErr != nil {
		nqs.Value, nqs.Error = os.Getenv(envNVFP4QMV), nqErr.Error()
	}
	tile1, dtErr := decodeTileFromEnv()
	tile := "8"
	if tile1 {
		tile = "1"
	}
	dts := add("kernels", envDecodeTile, tile, "8", "rows of a single-token decode's projection tile: 1 is faster, 8 matches verify forwards")
	if dtErr != nil {
		dts.Value, dts.Error = os.Getenv(envDecodeTile), dtErr.Error()
	}
	as, asErr := attnShortFromEnv()
	at := add("kernels", envAttnShort, onOff(as), "on", "fused relative attention for local windows and short histories too (bit-identical with the FP32 query)")
	if asErr != nil {
		at.Value, at.Error = os.Getenv(envAttnShort), asErr.Error()
	}

	// --- memory and debugging -----------------------------------------------
	const mem, dbg = "memory", "debug"
	add(mem, envMLXCacheMB, strconv.Itoa(mlxCacheLimitMB())+" MB", strconv.Itoa(defaultMLXCacheMB)+" MB", "cap on MLX's reusable buffer pool").Unused = noCache
	add(mem, envPrefillScratch, formatMB(prefillScratchBytes()), formatMB(DefaultChunkScratchBytes), "attention scratch per prefill chunk (smaller: smaller chunks)")
	expert(dbg, envRouteLog, off(cfg.RouteLog), "off", "append routing counts as JSON lines to this file").Unused = noCache
	every := ""
	if noCache == "" && cfg.RouteLog == "" {
		every = "no route log"
	}
	expert(dbg, envRouteLogEvery, strconv.Itoa(cfg.RouteLogEvery), strconv.Itoa(def.RouteLogEvery), "tokens between route log lines").Unused = firstNonEmpty(noCache, every)
	expert(dbg, envRouteTrace, off(cfg.RouteTrace), "off", "binary routing trace file").Unused = noCache
	expert(dbg, envExpertEvents, onOff(cfg.Events), "on", "live per-token expert events at /api/inkling/experts, recorded only while read (0 turns off, always records without readers)").Unused = noCache
	add(dbg, envMemLog, onOff(memLog), "off", "1 logs memory per forward")
	rows := make([]api.InklingSetting, len(out))
	for i, s := range out {
		rows[i] = *s
	}
	return rows
}

const (
	envPrefillScratch = "OLLAMA_INKLING_PREFILL_SCRATCH_MB"
	envMemLog         = "OLLAMA_INKLING_MEMLOG"
)

func envSet(name string) bool { return strings.TrimSpace(os.Getenv(name)) != "" }

func onOff(b bool) string {
	if b {
		return "on"
	}
	return "off"
}

func formatMB(bytes int64) string {
	if bytes%(1<<20) == 0 && bytes%1e6 != 0 {
		return strconv.FormatInt(bytes>>20, 10) + " MiB"
	}
	return strconv.FormatFloat(float64(bytes)/1e6, 'g', -1, 64) + " MB"
}

func formatBias(b float32) string {
	if b == 0 {
		return "off"
	}
	return fmt.Sprint(b)
}

func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

func firstNonEmpty(s ...string) string {
	for _, v := range s {
		if v != "" {
			return v
		}
	}
	return ""
}
