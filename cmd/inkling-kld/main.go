// Command inkling-kld measures how far SSD expert cache policies of an
// Inkling2 oQ model move its next-token distribution from the exact model.
//
// It loads the model from the local Ollama store through the runner's code
// path (model.Open, model.New, LoadManifestTensors, LoadWeights) with the
// expert cache on, runs the text teacher-forced one token per forward (decode
// steps, so the cache policy is what is measured) in exact mode, saves each
// position's reference log-probabilities, then replays the same tokens under
// each policy and reports KL(exact || policy), top-1 agreement, NLL change,
// experts fetched, routes dropped and time per token.
//
// Before loading it checks free memory (a RAM gate) and while running it
// aborts when macOS memory pressure turns critical. Build it outside the repo
// root binary, e.g.
//
//	go build -o runs/inkling-kld ./cmd/inkling-kld
//
// and run it from the repository (the MLX library is found via ./build).
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/model/inkling2"
)

type options struct {
	model, text, tokens, out, ref, plan, trace, policies string
	prefetch, prefetchN, prefetchCooc                    string
	ctx, prefill, topK, maxTokens, prefetchDepth         int
	budgetMB, marginGB, scratchMB, prefetchMB            float64
	dryRun                                               bool
}

func main() {
	var o options
	flag.StringVar(&o.model, "model", "inkling2-mini:oq25e", "model name in the local Ollama store")
	flag.StringVar(&o.text, "text", "", "text file to score; a line holding only %%% starts a new document")
	flag.StringVar(&o.tokens, "tokens", "", "token file instead of -text: ids separated by spaces or commas, %%% lines split documents")
	flag.IntVar(&o.ctx, "ctx", 2048, "context window: documents are cut into windows of this many tokens, each with fresh caches")
	flag.IntVar(&o.prefill, "prefill", 0, "tokens of each window run in one unscored forward before the decode steps")
	flag.IntVar(&o.maxTokens, "max-tokens", 0, "use at most this many tokens in all (0: all)")
	flag.IntVar(&o.topK, "topk", 256, "reference log-probabilities kept per position (0: full vocabulary, ~1.6 MB per position)")
	flag.Float64Var(&o.budgetMB, "budget-mb", 2500, "resident expert budget in MB (sets OLLAMA_INKLING_EXPERT_BUDGET_MB)")
	flag.StringVar(&o.plan, "plan", "", "expert plan file (sets OLLAMA_INKLING_EXPERT_PLAN; default ~/.ollama/inkling/plan.json if present)")
	flag.StringVar(&o.policies, "policies", "", "comma-separated policies after the exact reference, e.g. weight:0.05,mass:0.1,rank:2,fast:drop")
	flag.StringVar(&o.out, "out", "runs/kld", "output directory (results.jsonl, reference file)")
	flag.StringVar(&o.ref, "ref", "", "reference file (default <out>/ref.bin); reused when it matches the tokens and settings")
	flag.StringVar(&o.trace, "trace", "", "route trace file (sets OLLAMA_INKLING_ROUTE_TRACE); records every policy run")
	flag.Float64Var(&o.marginGB, "margin-gb", 2.5, "RAM gate: reclaimable memory that must stay free")
	flag.Float64Var(&o.scratchMB, "scratch-mb", 800, "RAM gate: MLX scratch and load-time buffers")
	flag.StringVar(&o.prefetch, "prefetch", "", "comma-separated prefetch settings, each policy runs once per setting: off, router, cooc, both[:N[:depth]] (default: OLLAMA_INKLING_PREFETCH, else both)")
	flag.StringVar(&o.prefetchN, "prefetch-n", "", "comma-separated N for settings that do not give one, e.g. 8,16 (default 16)")
	flag.IntVar(&o.prefetchDepth, "prefetch-depth", 0, "visits ahead for settings that do not give it (default 1)")
	flag.StringVar(&o.prefetchCooc, "prefetch-cooc", "", "co-occurrence warm start from trace_tools.py cooc (sets OLLAMA_INKLING_PREFETCH_COOC)")
	flag.Float64Var(&o.prefetchMB, "prefetch-mb", 0, "staging pool MB (sets OLLAMA_INKLING_PREFETCH_MB; default 128); the RAM gate counts it")
	flag.BoolVar(&o.dryRun, "dry-run", false, "check the RAM gate and the inputs, do not load the model")
	flag.Parse()
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo})))
	if err := run(o); err != nil {
		fmt.Fprintln(os.Stderr, "inkling-kld:", err)
		os.Exit(1)
	}
}

func run(o options) error {
	var policies []inkling2.ExpertPolicy
	for _, spec := range strings.Split(o.policies, ",") {
		if strings.TrimSpace(spec) == "" {
			continue
		}
		p, err := inkling2.ParseExpertPolicy(spec)
		if err != nil {
			return err
		}
		policies = append(policies, p)
	}
	prefetch, err := parsePrefetch(o)
	if err != nil {
		return err
	}
	if (o.text == "") == (o.tokens == "") {
		return fmt.Errorf("give exactly one of -text and -tokens")
	}
	if err := os.MkdirAll(o.out, 0o755); err != nil {
		return err
	}
	if o.ref == "" {
		o.ref = filepath.Join(o.out, "ref.bin")
	}
	os.Setenv("OLLAMA_INKLING_EXPERT_BUDGET_MB", fmt.Sprint(o.budgetMB))
	os.Setenv("OLLAMA_INKLING_EXPERT_MODE", "exact")
	if o.plan != "" {
		os.Setenv("OLLAMA_INKLING_EXPERT_PLAN", o.plan)
	}
	if o.trace != "" {
		os.Setenv("OLLAMA_INKLING_ROUTE_TRACE", o.trace)
	}
	if o.prefetchCooc != "" {
		os.Setenv("OLLAMA_INKLING_PREFETCH_COOC", o.prefetchCooc)
	}
	if o.prefetchMB > 0 {
		os.Setenv("OLLAMA_INKLING_PREFETCH_MB", fmt.Sprint(o.prefetchMB))
	}
	poolMB := 128.0
	if v, err := strconv.ParseFloat(os.Getenv("OLLAMA_INKLING_PREFETCH_MB"), 64); err == nil && v >= 0 {
		poolMB = v
	}
	o.scratchMB += poolMB

	if level, err := pressureLevel(); err == nil && level >= 2 {
		return fmt.Errorf("memory pressure is already %s (level %d); free memory first", pressureName(level), level)
	}

	worker, err := mlxthread.Start("inkling-kld", func() error {
		if err := mlx.CheckInit(); err != nil {
			return fmt.Errorf("MLX not available: %w", err)
		}
		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
	if err != nil {
		return err
	}
	defer worker.Stop(context.Background(), mlx.ClearCache)
	return worker.Do(context.Background(), func() error { return evaluate(o, policies, prefetch) })
}

// parsePrefetch expands -prefetch over -prefetch-n: "off" runs once, a
// setting with its own N once, the others once per N.
func parsePrefetch(o options) ([]inkling2.PrefetchSetting, error) {
	ns := []int{0}
	if strings.TrimSpace(o.prefetchN) != "" {
		ns = nil
		for _, f := range strings.Split(o.prefetchN, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(f))
			if err != nil || n < 1 {
				return nil, fmt.Errorf("-prefetch-n %q: want integers >= 1", o.prefetchN)
			}
			ns = append(ns, n)
		}
	}
	var out []inkling2.PrefetchSetting
	seen := map[string]bool{}
	for _, spec := range strings.Split(o.prefetch, ",") {
		spec = strings.TrimSpace(spec)
		if spec == "" {
			continue
		}
		for _, n := range ns {
			p, err := inkling2.ParsePrefetchSetting(spec, n, o.prefetchDepth)
			if err != nil {
				return nil, err
			}
			if !seen[p.String()] {
				seen[p.String()] = true
				out = append(out, p)
			}
		}
	}
	return out, nil
}

func evaluate(o options, policies []inkling2.ExpertPolicy, prefetch []inkling2.PrefetchSetting) error {
	tf, err := inkling2.OpenTeacherForced(o.model)
	if err != nil {
		return err
	}
	defer tf.Close()

	var docs [][]int32
	if o.tokens != "" {
		data, err := os.ReadFile(o.tokens)
		if err != nil {
			return err
		}
		if docs, err = inkling2.ParseTokenFile(string(data)); err != nil {
			return err
		}
	} else {
		data, err := os.ReadFile(o.text)
		if err != nil {
			return err
		}
		for _, doc := range inkling2.SplitDocuments(string(data)) {
			docs = append(docs, tf.Tokenizer().Encode(doc, true))
		}
	}
	docs = capTokens(docs, o.maxTokens)
	total := 0
	for _, d := range docs {
		total += len(d)
	}
	if total == 0 {
		return fmt.Errorf("no tokens to score")
	}

	ctx := min(o.ctx, maxLen(docs))
	g := gate{
		fixed: tf.FixedBytes(), budget: tf.BudgetBytes(), kv: tf.KVBytes(ctx),
		scratch: int64(o.scratchMB * 1e6), margin: int64(o.marginGB * 1e9),
	}
	if g.reclaimable, err = reclaimableBytes(); err != nil {
		return fmt.Errorf("RAM gate: %w", err)
	}
	fmt.Fprintf(os.Stderr, "RAM gate: need %.2f GB (weights %.2f + experts %.2f + KV %.2f + scratch %.2f + margin %.2f), reclaimable %.2f GB\n",
		gb(g.need()), gb(g.fixed), gb(g.budget), gb(g.kv), gb(g.scratch), gb(g.margin), gb(g.reclaimable))
	fmt.Fprintf(os.Stderr, "input: %d documents, %d tokens, context %d, prefill %d, %d policies x %d prefetch settings after the reference\n", len(docs), total, o.ctx, o.prefill, len(policies), max(1, len(prefetch)))
	if !g.ok() {
		return fmt.Errorf("RAM gate refused: %.2f GB reclaimable < %.2f GB needed; quit other apps or lower -budget-mb", gb(g.reclaimable), gb(g.need()))
	}
	if o.dryRun {
		fmt.Fprintln(os.Stderr, "dry run: gate passed, not loading")
		return nil
	}
	stop := watchdog(time.Second / 2)
	defer stop()

	start := time.Now()
	if err := tf.Load(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s (MLX active %.2f GB)\n", time.Since(start).Seconds(), gb(int64(mlx.ActiveMemory())))

	f, err := os.OpenFile(filepath.Join(o.out, "results.jsonl"), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	input := o.text + o.tokens
	stamp := time.Now().UTC().Format(time.RFC3339)
	var results []inkling2.PolicyResult
	err = tf.Run(inkling2.TeacherForcedOptions{
		Docs: docs, Context: o.ctx, Prefill: o.prefill, TopK: o.topK, RefPath: o.ref, Policies: policies, Prefetch: prefetch, Progress: os.Stderr,
	}, func(r inkling2.PolicyResult) error {
		results = append(results, r)
		line := map[string]any{"time": stamp, "model": o.model, "input": input, "ctx": o.ctx, "prefill": o.prefill, "plan": o.plan}
		data, _ := json.Marshal(r)
		json.Unmarshal(data, &line)
		data, _ = json.Marshal(line)
		fmt.Fprintf(os.Stderr, "%s prefetch %s: kld mean %.4g p95 %.4g, top-1 %.3f, %.1f fetched/token, %.0f ms/token (read wait %.1f), %.1f prefetch reads, %.1f staged hits, %.1f wasted per token\n",
			r.Policy, r.Prefetch, r.KLDMean, r.KLDP95, r.Top1Agree, r.Fetched, r.MsPerToken, r.ReadWaitMs, r.PrefetchReads, r.StagedHits+r.InflightHits+r.Takeovers, r.WastedReads)
		_, err := f.Write(append(data, '\n'))
		return err
	})
	printSummary(results)
	return err
}

func capTokens(docs [][]int32, limit int) [][]int32 {
	if limit <= 0 {
		return docs
	}
	var out [][]int32
	for _, d := range docs {
		if limit <= 0 {
			break
		}
		d = d[:min(len(d), limit)]
		limit -= len(d)
		out = append(out, d)
	}
	return out
}

func maxLen(docs [][]int32) int {
	n := 0
	for _, d := range docs {
		n = max(n, len(d))
	}
	return n
}

func printSummary(results []inkling2.PolicyResult) {
	if len(results) == 0 {
		return
	}
	fmt.Printf("\n%-28s %-12s %9s %9s %9s %7s %9s %8s %8s %8s %8s %8s %8s %8s %7s\n", "policy", "prefetch", "kld_mean", "kld_p95", "kld_max", "top1", "dNLL",
		"fetch/t", "drop/t", "ms/tok", "wait/t", "pfrd/t", "hit/t", "waste/t", "recall")
	for _, r := range results {
		name := r.Policy
		if r.Reference {
			name += " (reference)"
		}
		fmt.Printf("%-28s %-12s %9.4g %9.4g %9.4g %7.4f %+9.4f %8.1f %8.2f %8.1f %8.1f %8.1f %8.1f %8.1f %7.3f\n", name, r.Prefetch, r.KLDMean, r.KLDP95, r.KLDMax,
			r.Top1Agree, r.NLLDelta, r.Fetched, r.Dropped, r.MsPerToken, r.ReadWaitMs, r.PrefetchReads, r.StagedHits+r.InflightHits+r.Takeovers, r.WastedReads, r.RecallPrefetch)
	}
	fmt.Println("wait/t: ms waited for expert bytes; pfrd/t: prefetch reads; hit/t: misses served by prefetch; waste/t: prefetch reads unused; recall: share of read misses predicted (-1: none)")
	r := results[0]
	fmt.Printf("%d positions, reference top-%d (mean tail mass %.2g), budget %.0f MB (%d slots)\n", r.Positions, r.RefTopK, r.RefTailMass, r.BudgetMB, r.Slots)
}

func gb(b int64) float64 { return float64(b) / 1e9 }
