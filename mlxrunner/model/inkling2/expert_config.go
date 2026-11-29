package inkling2

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/manifest"
)

// The SSD expert cache keeps a budgeted number of each layer's experts of an
// oQ checkpoint resident in slot banks and reads the others from the model's
// blob files on demand. See INKLING.md for the configuration.
const (
	envExpertBudget     = "OLLAMA_INKLING_EXPERT_BUDGET_MB"
	envExpertMode       = "OLLAMA_INKLING_EXPERT_MODE"
	envExpertPlan       = "OLLAMA_INKLING_EXPERT_PLAN"
	envRouteLog         = "OLLAMA_INKLING_ROUTE_LOG"
	envRouteLogEvery    = "OLLAMA_INKLING_ROUTE_LOG_EVERY"
	envExpertReaders    = "OLLAMA_INKLING_EXPERT_READERS"
	envReadChunkKB      = "OLLAMA_INKLING_READ_CHUNK_KB"
	envExpertPromote    = "OLLAMA_INKLING_EXPERT_PROMOTE"
	envExpertFastTokens = "OLLAMA_INKLING_EXPERT_FAST_TOKENS"
	envFastPolicy       = "OLLAMA_INKLING_FAST_POLICY"
	envMLXCacheMB       = "OLLAMA_INKLING_MLX_CACHE_MB"
	envThresholdRule    = "OLLAMA_INKLING_THRESHOLD_RULE"
	envThreshold        = "OLLAMA_INKLING_THRESHOLD"
	envThresholdRenorm  = "OLLAMA_INKLING_THRESHOLD_RENORM"
	envThresholdVisits  = "OLLAMA_INKLING_THRESHOLD_VISITS"
	envRouteTrace       = "OLLAMA_INKLING_ROUTE_TRACE"
	envPrefetch         = "OLLAMA_INKLING_PREFETCH"
	envPrefetchN        = "OLLAMA_INKLING_PREFETCH_N"
	envPrefetchDepth    = "OLLAMA_INKLING_PREFETCH_DEPTH"
	envPrefetchMB       = "OLLAMA_INKLING_PREFETCH_MB"
	envPrefetchCooc     = "OLLAMA_INKLING_PREFETCH_COOC"
	envDirectSlots      = "OLLAMA_INKLING_DIRECT_SLOTS"
	envOverlap          = "OLLAMA_INKLING_OVERLAP"
	envSkipDropped      = "OLLAMA_INKLING_SKIP_DROPPED"
	envEdgeSlots        = "OLLAMA_INKLING_EDGE_SLOTS"

	// expertModeParameter is the Modelfile parameter (PARAMETER expert_mode
	// exact|fast) read from the model's params layer at load.
	expertModeParameter = "expert_mode"
)

type expertMode int

const (
	// expertModeFast routes each decode token among the resident experts and
	// promotes frequently missed experts between tokens.
	expertModeFast expertMode = iota
	// expertModeExact keeps the model's routing and reads missing experts
	// before the layer runs.
	expertModeExact
	// expertModeThreshold keeps the model's top-k and reads a missing expert
	// only when the threshold rule says it matters; the others are dropped.
	expertModeThreshold
)

func (m expertMode) String() string {
	switch m {
	case expertModeExact:
		return "exact"
	case expertModeThreshold:
		return "threshold"
	}
	return "fast"
}

func parseExpertMode(s string) (expertMode, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "fast":
		return expertModeFast, nil
	case "exact":
		return expertModeExact, nil
	case "", "threshold":
		// Default since 2026-11-21: KLD sweep on real weights (INKLING.md).
		return expertModeThreshold, nil
	}
	return 0, fmt.Errorf("Inkling2 expert_mode %q: want exact, fast or threshold", s)
}

type expertCacheConfig struct {
	BudgetBytes int64
	// AutoBudget is set when BudgetBytes was chosen from free memory.
	AutoBudget autoBudget
	Mode       expertMode
	Plan       *expertPlan
	// RouteLog appends routing counts and mass per (layer, pass, expert) as
	// JSON lines every RouteLogEvery tokens.
	RouteLog      string
	RouteLogEvery int
	// Readers is the number of parallel blob readers.
	Readers int
	// ReadChunkKB splits on-demand expert reads into jobs of this many KB
	// shared by all readers (0: one reader per expert).
	ReadChunkKB int
	// Promote bounds the experts the fast mode starts reading per token.
	Promote int
	// FastTokens is the largest number of tokens per sequence in a forward
	// that the fast mode routes among resident experts. Longer forwards
	// (prefill) route exactly.
	FastTokens int
	// FastPolicy sets how the fast mode treats a chosen expert that is not
	// resident: substitute the next resident expert, drop it (weight 0), or
	// drop it and scale the other weights back to the original total.
	FastPolicy fastPolicy
	// Threshold is the threshold mode's rule for fetching missing experts.
	Threshold thresholdPolicy
	// RouteTrace appends one binary record per (token row, MoE visit) to
	// this file (see route_trace.go).
	RouteTrace string
	// Prefetch configures next-visit expert prefetch (expert_prefetch.go).
	Prefetch prefetchConfig
	// Events keeps the live expert event feed (expert_events.go).
	Events bool
	// DraftRows is the SSD-aware speculative verify policy
	// (expert_draft_rows.go); off by default.
	DraftRows draftRowPolicy
	// DirectSlots writes read experts straight into the slot banks' unified
	// memory (expert_slots.go loadDirect) instead of through a staging buffer
	// and an MLX slice update. Same bytes; on by default.
	DirectSlots bool
	// Overlap queues a decode visit's resident routes before its SSD reads
	// finish (expert_slots.go overlapped). Same result; on by default; needs
	// DirectSlots.
	Overlap bool
	// SkipDropped leaves the routes a threshold policy drops (weight 0) out
	// of a decode visit's expert gathers instead of running them on a stand-in
	// expert; their outputs are zeros either way. On by default.
	SkipDropped bool
	// EdgeSlots scales the slot share of layers visited once per forward
	// (default 1: shares follow the visit counts).
	EdgeSlots float64
}

type fastPolicy int

const (
	fastSubstitute fastPolicy = iota
	fastDrop
	fastDropRenorm
)

func parseFastPolicy(s string) (fastPolicy, error) {
	switch s {
	case "", "substitute":
		return fastSubstitute, nil
	case "drop":
		return fastDrop, nil
	case "drop-renorm":
		return fastDropRenorm, nil
	}
	return 0, fmt.Errorf("%s %q: want substitute, drop or drop-renorm", envFastPolicy, s)
}

func (p fastPolicy) String() string {
	switch p {
	case fastDrop:
		return "drop"
	case fastDropRenorm:
		return "drop-renorm"
	}
	return "substitute"
}

func defaultExpertCacheConfig() expertCacheConfig {
	return expertCacheConfig{RouteLogEvery: 64, Readers: 8, ReadChunkKB: 1024, Promote: 4, FastTokens: 8, Threshold: defaultThresholdPolicy, Prefetch: defaultPrefetchConfig(), Events: true, DirectSlots: true, Overlap: true, SkipDropped: true}
}

// expertPlan is ~/.ollama/inkling/plan.json (or OLLAMA_INKLING_EXPERT_PLAN):
//
//	{
//	  "version": 1,
//	  "experts": 128,          // optional check against the model
//	  "budget_mb": 6000,       // optional, used when the env budget is unset
//	  "layers": [
//	    {"layer": 0, "slots": 40, "pinned": [3, 17], "warm": [5, 9]},
//	    ...
//	  ]
//	}
//
// "slots" are relative weights: the budget is shared in proportion to them
// (each layer at least top-k slots, at most all experts). Layers missing from
// the plan weigh as many as their visits per token. "pinned" experts are
// loaded at model load and never evicted; "warm" experts fill the remaining
// slots at load before the cache adapts.
type expertPlan struct {
	Version  int               `json:"version"`
	Experts  int               `json:"experts,omitempty"`
	BudgetMB float64           `json:"budget_mb,omitempty"`
	Layers   []expertPlanLayer `json:"layers"`
}

type expertPlanLayer struct {
	Layer  int   `json:"layer"`
	Slots  int   `json:"slots"`
	Pinned []int `json:"pinned,omitempty"`
	Warm   []int `json:"warm,omitempty"`
}

func readExpertPlan(path string) (*expertPlan, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var plan expertPlan
	if err := json.Unmarshal(data, &plan); err != nil {
		return nil, fmt.Errorf("parse expert plan %s: %w", path, err)
	}
	if plan.Version != 1 {
		return nil, fmt.Errorf("expert plan %s: version %d, want 1", path, plan.Version)
	}
	return &plan, nil
}

func (p *expertPlan) layer(i int) *expertPlanLayer {
	if p == nil {
		return nil
	}
	for j := range p.Layers {
		if p.Layers[j].Layer == i {
			return &p.Layers[j]
		}
	}
	return nil
}

// loadExpertCacheConfig reads the cache settings for a model. The cache is
// enabled when a budget is set (env or plan). The mode comes from the env,
// else from the model's Modelfile parameters, else fast.
func loadExpertCacheConfig(params map[string]any) (expertCacheConfig, bool, error) {
	cfg := defaultExpertCacheConfig()
	planPath := os.Getenv(envExpertPlan)
	explicitPlan := planPath != ""
	if !explicitPlan {
		if home, err := os.UserHomeDir(); err == nil {
			planPath = filepath.Join(home, ".ollama", "inkling", "plan.json")
		}
	}
	if planPath != "" {
		plan, err := readExpertPlan(planPath)
		switch {
		case err == nil:
			cfg.Plan = plan
		case explicitPlan || !errors.Is(err, fs.ErrNotExist):
			return cfg, false, err
		}
	}
	if a, isAuto, err := parseAutoBudget(os.Getenv(envExpertBudget)); err != nil {
		return cfg, false, err
	} else if isAuto {
		cfg.AutoBudget = a
		free, ferr := reclaimableMemory()
		cfg.BudgetBytes = a.choose(free, ferr, cfg.Prefetch.PoolBytes, int64(mlxCacheLimitMB())<<20)
	} else if v := os.Getenv(envExpertBudget); v != "" {
		mb, err := strconv.ParseFloat(v, 64)
		if err != nil || mb < 0 {
			return cfg, false, fmt.Errorf("%s=%q: want megabytes", envExpertBudget, v)
		}
		cfg.BudgetBytes = int64(mb * 1e6)
	} else if cfg.Plan != nil {
		cfg.BudgetBytes = int64(cfg.Plan.BudgetMB * 1e6)
	}
	mode := os.Getenv(envExpertMode)
	if mode == "" {
		if v, ok := params[expertModeParameter].(string); ok {
			mode = v
		}
	}
	var err error
	if cfg.Mode, err = parseExpertMode(mode); err != nil {
		return cfg, false, err
	}
	if cfg.FastPolicy, err = parseFastPolicy(os.Getenv(envFastPolicy)); err != nil {
		return cfg, false, err
	}
	if cfg.Threshold, err = parseThresholdPolicy(os.Getenv(envThresholdRule), os.Getenv(envThreshold), os.Getenv(envThresholdRenorm)); err != nil {
		return cfg, false, err
	}
	if v := os.Getenv(envThresholdVisits); v != "" {
		if cfg.Threshold.Visits, err = parseVisitTaus(v); err != nil {
			return cfg, false, fmt.Errorf("%s: %w", envThresholdVisits, err)
		}
	}
	cfg.RouteLog = os.Getenv(envRouteLog)
	cfg.RouteTrace = os.Getenv(envRouteTrace)
	cfg.Events = expertEventsEnabled()
	if cfg.DraftRows, err = draftRowPolicyFromEnv(); err != nil {
		return cfg, false, err
	}
	if cfg.Prefetch.Predictor, err = parsePrefetchPredictor(os.Getenv(envPrefetch)); err != nil {
		return cfg, false, err
	}
	cfg.Prefetch.CoocPath = os.Getenv(envPrefetchCooc)
	if v := os.Getenv(envPrefetchMB); v != "" {
		mb, err := strconv.ParseFloat(v, 64)
		if err != nil || mb < 0 {
			return cfg, false, fmt.Errorf("%s=%q: want megabytes", envPrefetchMB, v)
		}
		cfg.Prefetch.PoolBytes = int64(mb * 1e6)
	}
	for _, setting := range []struct {
		name string
		dst  *int
		min  int
	}{
		{envRouteLogEvery, &cfg.RouteLogEvery, 1},
		{envExpertReaders, &cfg.Readers, 1},
		{envReadChunkKB, &cfg.ReadChunkKB, 0},
		{envExpertPromote, &cfg.Promote, 0},
		{envExpertFastTokens, &cfg.FastTokens, 0},
		{envPrefetchN, &cfg.Prefetch.N, 1},
		{envPrefetchDepth, &cfg.Prefetch.Depth, 1},
	} {
		if v := os.Getenv(setting.name); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil || n < setting.min {
				return cfg, false, fmt.Errorf("%s=%q: want an integer >= %d", setting.name, v, setting.min)
			}
			*setting.dst = n
		}
	}
	switch v := os.Getenv(envDirectSlots); v {
	case "":
	case "1", "on", "true":
		cfg.DirectSlots = true
	case "0", "off", "false":
		cfg.DirectSlots = false
	default:
		return cfg, false, fmt.Errorf("%s=%q: want on or off", envDirectSlots, v)
	}
	switch v := os.Getenv(envOverlap); v {
	case "":
	case "1", "on", "true":
		cfg.Overlap = true
	case "0", "off", "false":
		cfg.Overlap = false
	default:
		return cfg, false, fmt.Errorf("%s=%q: want on or off", envOverlap, v)
	}
	switch v := os.Getenv(envSkipDropped); v {
	case "":
	case "1", "on", "true":
		cfg.SkipDropped = true
	case "0", "off", "false":
		cfg.SkipDropped = false
	default:
		return cfg, false, fmt.Errorf("%s=%q: want on or off", envSkipDropped, v)
	}
	if v := os.Getenv(envEdgeSlots); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil || !(f > 0 && f <= 10) {
			return cfg, false, fmt.Errorf("%s=%q: want a number in (0, 10]", envEdgeSlots, v)
		}
		cfg.EdgeSlots = f
	}
	cfg.Prefetch.NSet = os.Getenv(envPrefetchN) != ""
	return cfg, cfg.BudgetBytes > 0, nil
}

// readModelParams returns the Modelfile parameters stored in a manifest.
func readModelParams(m *manifest.Manifest) (map[string]any, error) {
	for _, layer := range m.Layers {
		if layer.MediaType != manifest.MediaTypeImageParams {
			continue
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return nil, err
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		params := map[string]any{}
		if err := json.Unmarshal(data, &params); err != nil {
			return nil, fmt.Errorf("parse model parameters: %w", err)
		}
		return params, nil
	}
	return nil, nil
}

// allocateSlots shares budget bytes among layers in proportion to weights.
// Each layer gets between minSlots and experts slots; perExpert holds one
// expert's bytes per layer.
func allocateSlots(perExpert []int64, weights []float64, budget int64, experts, minSlots int) ([]int, error) {
	n := len(perExpert)
	slots := make([]int, n)
	total := func(s []int) int64 {
		var sum int64
		for i, v := range s {
			sum += int64(v) * perExpert[i]
		}
		return sum
	}
	for i := range slots {
		slots[i] = experts
	}
	if total(slots) <= budget {
		return slots, nil
	}
	for i := range slots {
		slots[i] = minSlots
	}
	if need := total(slots); need > budget {
		return nil, fmt.Errorf("Inkling2 expert budget %.0f MB is below the minimum of %d experts per layer (%.0f MB)",
			float64(budget)/1e6, minSlots, float64(need)/1e6)
	}
	at := func(k float64) []int {
		s := make([]int, n)
		for i := range s {
			s[i] = min(experts, max(minSlots, int(math.Floor(k*weights[i]))))
		}
		return s
	}
	lo, hi := 0.0, 1.0
	for total(at(hi)) <= budget && hi < 1e12 {
		hi *= 2
	}
	for range 100 {
		mid := (lo + hi) / 2
		if total(at(mid)) <= budget {
			lo = mid
		} else {
			hi = mid
		}
	}
	slots = at(lo)
	// Hand out what the rounding left, to the layers furthest below their share.
	for {
		used := total(slots)
		best, gap := -1, math.Inf(-1)
		for i := range slots {
			if slots[i] >= experts || used+perExpert[i] > budget {
				continue
			}
			if g := lo*weights[i] - float64(slots[i]); g > gap {
				best, gap = i, g
			}
		}
		if best < 0 {
			return slots, nil
		}
		slots[best]++
	}
}

// slotOrder lists the experts placed in a layer's slots at load: the pinned
// experts first, then the warm ones, then the remaining ids in order.
func slotOrder(plan *expertPlanLayer, experts, slots int) (order []int, pinned int) {
	seen := make([]bool, experts)
	add := func(ids []int, limit int) {
		for _, id := range ids {
			if id >= 0 && id < experts && !seen[id] && len(order) < limit {
				seen[id] = true
				order = append(order, id)
			}
		}
	}
	if plan != nil {
		// A partly resident layer keeps one slot evictable.
		limit := slots
		if slots < experts {
			limit = slots - 1
		}
		add(plan.Pinned, limit)
		pinned = len(order)
		add(plan.Warm, slots)
	}
	for id := range experts {
		if len(order) == slots {
			break
		}
		if !seen[id] {
			seen[id] = true
			order = append(order, id)
		}
	}
	return order, pinned
}

// sortedCopy returns a sorted copy of ids.
func sortedCopy(ids []int32) []int32 {
	s := slices.Clone(ids)
	slices.Sort(s)
	return s
}
