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
//
// Long context and tiered KV: -kv bf16,tiered runs every policy once per KV
// setting of the global layers (the reference always uses bf16 KV); the
// -kv-* flags set the tiers (else OLLAMA_INKLING_KV_*). -score-last M scores
// only the last M positions of each -ctx window after a chunked, unscored
// prefill of the rest (-prefill-chunk, auto by default). -buckets gives the
// position buckets of the per-bucket KLD / NLL report.
//
// Chat evaluation: -chat FILE.jsonl (one Ollama chat message per line,
// {"role", "content"}, optional "tool_name", "thinking", "score": true) is
// rendered with Ollama's Inkling 2 renderer into one token stream, so the
// chat roles are real, and only the messages of -score-role (default
// assistant; with any "score": true line, only those) are scored, each as
// decode steps after a chunked, unscored prefill of what precedes it.
// -kv-pin none,system+user runs every tiered setting once per pin setting
// (roles kept bf16, '+' between roles; default OLLAMA_INKLING_KV_PIN, else
// system+user), -kv-pin-max the pin budget (OLLAMA_INKLING_KV_PIN_MAX, 8192).
//
// -generate FILE runs greedy generation instead (needle tests, runs/needle.py):
// FILE is JSON {"segments": ["context", "question 1", ...]}; the context is
// prefilled, then after each question the model answers greedily up to a
// newline or -max-new tokens, once per -kv setting. Results go to
// <out>/generate.jsonl.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"runtime/pprof"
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

	kv, buckets, generate, scoreAt                  string
	chat, scoreRole, kvPin                          string
	kvPinMax                                        int
	kvRecent, kvQ8, kvQ4, kvFloor, kvBlock, kvGroup int
	scoreLast, prefillChunk, maxNew                 int
	chunkScratchMB                                  float64
}

func main() {
	var o options
	flag.StringVar(&o.model, "model", "inkling2-mini:oq4e", "model name in the local Ollama store")
	flag.StringVar(&o.text, "text", "", "text file to score; a line holding only %%% starts a new document")
	flag.StringVar(&o.chat, "chat", "", "chat JSONL file instead of -text: one message {role, content[, tool_name, thinking, score]} per line, rendered with the Inkling 2 template; scores -score-role messages")
	flag.StringVar(&o.scoreRole, "score-role", "assistant", "with -chat: role of the scored messages (only those with \"score\": true if any line sets it)")
	flag.StringVar(&o.kvPin, "kv-pin", "", "comma-separated pin settings, each tiered KV setting runs once per setting: none or roles joined by '+' (system, user, tool), e.g. none,system+user (default: OLLAMA_INKLING_KV_PIN, else system+user)")
	flag.IntVar(&o.kvPinMax, "kv-pin-max", -1, "pinned tokens per sequence at most, 0 no cap (OLLAMA_INKLING_KV_PIN_MAX, default 8192)")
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
	flag.StringVar(&o.kv, "kv", "", "comma-separated KV settings of the global layers, each policy runs once per setting: bf16, tiered (default: OLLAMA_INKLING_KV, else bf16); the reference always uses bf16")
	flag.IntVar(&o.kvRecent, "kv-recent", -1, "tiered: newest tokens kept bf16 (OLLAMA_INKLING_KV_RECENT, default 256)")
	flag.IntVar(&o.kvQ8, "kv-q8", -1, "tiered: 8-bit up to this age (OLLAMA_INKLING_KV_Q8, default 4096)")
	flag.IntVar(&o.kvQ4, "kv-q4", -1, "tiered: 4-bit up to this age (OLLAMA_INKLING_KV_Q4, default 12288)")
	flag.IntVar(&o.kvFloor, "kv-floor", -1, "tiered: bits of older tokens, 4 or 3 (OLLAMA_INKLING_KV_FLOOR, default 4)")
	flag.IntVar(&o.kvBlock, "kv-block", -1, "tiered: demotion block in tokens (OLLAMA_INKLING_KV_BLOCK, default 64)")
	flag.IntVar(&o.kvGroup, "kv-group", -1, "tiered: quantization group along head_dim (OLLAMA_INKLING_KV_GROUP, default 64)")
	flag.IntVar(&o.scoreLast, "score-last", 0, "score only the last M positions of each window; the rest is prefilled in chunks, unscored")
	flag.StringVar(&o.scoreAt, "score-at", "", "with -score-last: also score the M positions ending at each of these window offsets, e.g. 4096,12288 (islands of decode steps between chunked prefills)")
	flag.IntVar(&o.prefillChunk, "prefill-chunk", 0, "prefill forward width (0: auto, largest power of two <= 2048 whose dense attention buffers fit -chunk-scratch-mb)")
	flag.Float64Var(&o.chunkScratchMB, "chunk-scratch-mb", 512, "auto prefill chunk: attention scratch budget in MB (also counted by the RAM gate)")
	flag.StringVar(&o.buckets, "buckets", "4096,12288", "position bucket boundaries for the per-bucket report")
	flag.StringVar(&o.generate, "generate", "", "greedy generation mode: JSON file {\"segments\": [context, question...]} (see runs/needle.py)")
	flag.IntVar(&o.maxNew, "max-new", 24, "generation mode: tokens per answer at most")
	cpuProfile := flag.String("cpuprofile", "", "write a Go CPU profile of the whole run to this file")
	flag.Parse()
	if *cpuProfile != "" {
		f, err := os.Create(*cpuProfile)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		defer pprof.StopCPUProfile()
	}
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
	if inputs := btoi(o.text != "") + btoi(o.tokens != "") + btoi(o.chat != ""); o.generate == "" && inputs != 1 {
		return fmt.Errorf("give exactly one of -text, -tokens and -chat (or -generate)")
	}
	kvs, err := parseKV(o)
	if err != nil {
		return err
	}
	if len(policies) == 0 && (o.kv != "" || o.generate != "") {
		exact, _ := inkling2.ParseExpertPolicy("exact")
		policies = []inkling2.ExpertPolicy{exact}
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
	return worker.Do(context.Background(), func() error {
		if o.generate != "" {
			return generate(o, kvs)
		}
		return evaluate(o, policies, prefetch, kvs)
	})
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

func evaluate(o options, policies []inkling2.ExpertPolicy, prefetch []inkling2.PrefetchSetting, kvs []inkling2.KVSetting) error {
	tf, err := inkling2.OpenTeacherForced(o.model)
	if err != nil {
		return err
	}
	defer tf.Close()

	var docs [][]int32
	var scoreRanges [][2]int
	if o.chat != "" {
		msgs, err := loadChat(o.chat)
		if err != nil {
			return err
		}
		tok := tf.Tokenizer()
		ids, spans, err := renderChat(msgs, func(s string) []int32 { return tok.Encode(s, tok.AddBOS()) })
		if err != nil {
			return fmt.Errorf("-chat: %w", err)
		}
		if scoreRanges = chatScoreRanges(msgs, spans, o.scoreRole); len(scoreRanges) == 0 {
			return fmt.Errorf("-chat: no %s message to score", o.scoreRole)
		}
		docs = [][]int32{ids}
		o.ctx = max(o.ctx, len(ids))
		o.maxTokens = 0
		roles := map[string]int{}
		for k, m := range msgs {
			roles[m.Role] += spans[k][1] - spans[k][0]
		}
		fmt.Fprintf(os.Stderr, "chat: %d messages, %d tokens (by role %v), scored ranges %v\n", len(msgs), len(ids), roles, scoreRanges)
	} else if o.tokens != "" {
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
	// The reference always runs with bf16 KV.
	g, err := ramGate(o, tf, ctx, append([]inkling2.KVSetting{{}}, kvs...))
	if err != nil {
		return err
	}
	opts := inkling2.TeacherForcedOptions{
		Docs: docs, Context: o.ctx, Prefill: o.prefill, TopK: o.topK, RefPath: o.ref, Policies: policies, Prefetch: prefetch, Progress: os.Stderr,
		KV: kvs, ScoreLast: o.scoreLast, PrefillChunk: o.prefillChunk, ChunkScratchBytes: int64(o.chunkScratchMB * (1 << 20)),
		ScoreRanges: scoreRanges,
	}
	if opts.Buckets, err = parseInts(o.buckets); err != nil {
		return fmt.Errorf("-buckets: %w", err)
	}
	if opts.ScoreAt, err = parseInts(o.scoreAt); err != nil {
		return fmt.Errorf("-score-at: %w", err)
	}
	fmt.Fprintf(os.Stderr, "input: %d documents, %d tokens, context %d, prefill %d, score last %d, %d policies x %d prefetch settings x %d KV settings after the reference\n",
		len(docs), total, o.ctx, o.prefill, o.scoreLast, len(policies), max(1, len(prefetch)), max(1, len(kvs)))
	if o.scoreLast > 0 {
		n := max(0, ctx-o.scoreLast)
		plan := opts.PrefillPlan(n, tf.Heads())
		fmt.Fprintf(os.Stderr, "prefill of a full window: %d tokens in %d chunks (ends %v); %d scored positions in all\n", n, len(plan), plan, opts.Positions())
	}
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
	input := o.text + o.tokens + o.chat
	stamp := time.Now().UTC().Format(time.RFC3339)
	var results []inkling2.PolicyResult
	err = tf.Run(opts, func(r inkling2.PolicyResult) error {
		results = append(results, r)
		line := map[string]any{"time": stamp, "model": o.model, "input": input, "ctx": o.ctx, "prefill": o.prefill, "plan": o.plan}
		data, _ := json.Marshal(r)
		json.Unmarshal(data, &line)
		data, _ = json.Marshal(line)
		fmt.Fprintf(os.Stderr, "%s prefetch %s kv %s: kld mean %.4g p95 %.4g, top-1 %.3f, dNLL %+.4f (ppl %+.2f%%), %.1f fetched/token, %.0f ms/token (read wait %.1f), %.1f prefetch reads, %.1f staged hits, %.1f wasted per token, KV %.1f MB\n",
			r.Policy, r.Prefetch, r.KV, r.KLDMean, r.KLDP95, r.Top1Agree, r.NLLDelta, 100*r.PPLChange, r.Fetched, r.MsPerToken, r.ReadWaitMs, r.PrefetchReads, r.StagedHits+r.InflightHits+r.Takeovers, r.WastedReads, r.KVMB)
		if sp := inkling2.SplitProfileTimes(); sp.Forwards > 0 {
			per := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1e3 / float64(sp.Forwards) }
			parts := per(sp.Pre) + per(sp.Attention) + per(sp.FFNInput) + r.SyncWaitMs + per(sp.MoE) + per(sp.Tail)
			fmt.Fprintf(os.Stderr, "  split per token (%d forwards, %.1f visits each): pre-attention %.1f ms, attention %.1f, ffn input %.1f, router (sync) %.1f, moe %.1f, tail %.1f, head+rest %.1f, read wait %.1f, host %.1f\n",
				sp.Forwards, float64(sp.Visits)/float64(sp.Forwards), per(sp.Pre), per(sp.Attention), per(sp.FFNInput), r.SyncWaitMs, per(sp.MoE), per(sp.Tail),
				r.MsPerToken-parts-r.ReadWaitMs-r.HostMs-r.InstallMs, r.ReadWaitMs, r.HostMs)
		}
		fmt.Fprintf(os.Stderr, "  profile per token: %.1f routing syncs, GPU wait at syncs %.1f ms, host %.1f ms, installs %.1f ms, read wait %.1f ms, rest (graph build + final eval) %.1f ms; per forward %.1f segmented visits, %.1f segments\n",
			r.SyncsPerToken, r.SyncWaitMs, r.HostMs, r.InstallMs, r.ReadWaitMs, r.MsPerToken-r.SyncWaitMs-r.HostMs-r.InstallMs-r.ReadWaitMs, r.SegmentedPerFwd, r.SegmentsPerFwd)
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
	verify := false
	for _, r := range results {
		verify = verify || r.VerifyForwards > 0
	}
	if verify {
		fmt.Printf("\n%-44s %9s %9s %9s %10s %9s %11s\n", "verify-block policy", "kld_all", "kld_kept", "rough", "ms/verify", "kept/fwd", "ms/kepttok")
		for _, r := range results {
			if r.VerifyForwards == 0 {
				continue
			}
			fmt.Printf("%-44s %9.4g %9.4g %8.1f%% %10.1f %9.2f %11.1f\n", r.Policy, r.KLDMean, r.KLDKeptMean, 100*r.RoughRowFrac, r.MsPerVerify, r.KeptPerVerify, r.MsPerKeptToken)
		}
		fmt.Println("all drafts accepted (teacher-forced): kld_all = every row; kld_kept = rows before the first rough row; ms/kepttok = the ideal per-token time at full acceptance")
	}
	r := results[0]
	fmt.Printf("%d positions, reference top-%d (mean tail mass %.2g), budget %.0f MB (%d slots)\n", r.Positions, r.RefTopK, r.RefTailMass, r.BudgetMB, r.Slots)

	fmt.Printf("\n%-28s %-44s %-13s %9s %9s %7s %9s %8s\n", "policy", "kv", "positions", "n", "kld_mean", "top1", "dNLL", "ppl")
	for _, r := range results {
		name := r.Policy
		if r.Reference {
			name += " (reference)"
		}
		for _, b := range r.Buckets {
			span := fmt.Sprintf("%d-", b.From)
			if b.To >= 0 {
				span += fmt.Sprint(b.To)
			}
			fmt.Printf("%-28s %-44s %-13s %9d %9.4g %7.4f %+9.4f %+7.2f%%\n", name, r.KV, span, b.Positions, b.KLDMean, b.Top1Agree, b.NLLDelta, 100*b.PPLChange)
		}
		var tiers []string
		for _, t := range r.KVTiers {
			tiers = append(tiers, fmt.Sprintf("%s %.1f MB (%d tok)", bitsName(t.Bits), t.MB, t.Tokens))
		}
		fmt.Printf("%-28s %-44s KV of the global layers at the largest window: %.1f MB: %s\n", name, r.KV, r.KVMB, strings.Join(tiers, ", "))
	}
}

func bitsName(bits int) string {
	if bits >= 16 {
		return "bf16"
	}
	return fmt.Sprintf("q%d", bits)
}

func parseInts(s string) ([]int, error) {
	var out []int
	for _, f := range strings.Split(s, ",") {
		f = strings.TrimSpace(f)
		if f == "" {
			continue
		}
		n, err := strconv.Atoi(f)
		if err != nil || n < 0 || (len(out) > 0 && n <= out[len(out)-1]) {
			return nil, fmt.Errorf("%q: want ascending non-negative integers", s)
		}
		out = append(out, n)
	}
	return out, nil
}

// parseKV expands -kv with the tier flags over OLLAMA_INKLING_KV_*.
func parseKV(o options) ([]inkling2.KVSetting, error) {
	base, err := inkling2.KVTiersFromEnv()
	if err != nil {
		return nil, err
	}
	for _, f := range []struct {
		v   int
		dst *int
	}{{o.kvRecent, &base.Recent}, {o.kvQ8, &base.Q8}, {o.kvQ4, &base.Q4}, {o.kvFloor, &base.FloorBits}, {o.kvBlock, &base.Block}, {o.kvGroup, &base.GroupSize}} {
		if f.v >= 0 {
			*f.dst = f.v
		}
	}
	envPin, err := inkling2.KVPinFromEnv()
	if err != nil {
		return nil, err
	}
	pinMax := envPin.Max
	if o.kvPinMax >= 0 {
		pinMax = o.kvPinMax
	}
	pins := []inkling2.KVPin{envPin}
	pins[0].Max = pinMax
	if strings.TrimSpace(o.kvPin) != "" {
		pins = nil
		for _, f := range strings.Split(o.kvPin, ",") {
			if strings.TrimSpace(f) == "" {
				continue
			}
			p, err := inkling2.ParseKVPin(f, pinMax)
			if err != nil {
				return nil, err
			}
			pins = append(pins, p)
		}
	}
	spec := o.kv
	if spec == "" && o.generate != "" {
		spec = "bf16,tiered"
	}
	var out []inkling2.KVSetting
	for _, f := range strings.Split(spec, ",") {
		if strings.TrimSpace(f) == "" {
			continue
		}
		s, err := inkling2.ParseKVSetting(f, base)
		if err != nil {
			return nil, err
		}
		if s.Tiers == nil {
			out = append(out, s)
			continue
		}
		for _, p := range pins {
			s.Pin = p
			out = append(out, s)
		}
	}
	return out, nil
}

// ramGate prints the KV sizes and checks the gate for the largest of the
// KV settings at ctx tokens.
func ramGate(o options, tf *inkling2.TeacherForced, ctx int, kvs []inkling2.KVSetting) (gate, error) {
	g := gate{fixed: tf.FixedBytes(), budget: tf.BudgetBytes(), margin: int64(o.marginGB * 1e9)}
	for _, s := range kvs {
		kv := tf.KVBytesFor(ctx, s)
		fmt.Fprintf(os.Stderr, "KV at %d tokens, %s: %.3f GB (global layers %d visits, local windows, conv states)\n", ctx, s, gb(kv), tf.GlobalVisits())
		g.kv = max(g.kv, kv)
	}
	chunkScratch := int64(o.chunkScratchMB * (1 << 20))
	g.scratch = int64(o.scratchMB*1e6) + tf.AttentionScratchBytes(ctx, chunkScratch)
	var err error
	if g.reclaimable, err = reclaimableBytes(); err != nil {
		return g, fmt.Errorf("RAM gate: %w", err)
	}
	fmt.Fprintf(os.Stderr, "RAM gate: need %.2f GB (weights %.2f + experts %.2f + KV %.2f + scratch %.2f incl. attention %.2f + margin %.2f), reclaimable %.2f GB\n",
		gb(g.need()), gb(g.fixed), gb(g.budget), gb(g.kv), gb(g.scratch), gb(tf.AttentionScratchBytes(ctx, chunkScratch)), gb(g.margin), gb(g.reclaimable))
	return g, nil
}

// generate runs the -generate segments once per KV setting.
func generate(o options, kvs []inkling2.KVSetting) error {
	data, err := os.ReadFile(o.generate)
	if err != nil {
		return err
	}
	var in struct {
		Segments []string `json:"segments"`
	}
	if err := json.Unmarshal(data, &in); err != nil {
		return fmt.Errorf("%s: %w", o.generate, err)
	}
	tf, err := inkling2.OpenTeacherForced(o.model)
	if err != nil {
		return err
	}
	defer tf.Close()
	var segments [][]int32
	total := 0
	for i, seg := range in.Segments {
		ids := tf.Tokenizer().Encode(seg, i == 0)
		segments = append(segments, ids)
		total += len(ids)
	}
	if len(segments) < 2 {
		return fmt.Errorf("%s: want a context and at least one question", o.generate)
	}
	g, err := ramGate(o, tf, total+o.maxNew*(len(segments)-1), kvs)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generate: context %d tokens, %d questions, %d tokens in all, %d KV settings\n", len(segments[0]), len(segments)-1, total, len(kvs))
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
	f, err := os.OpenFile(filepath.Join(o.out, "generate.jsonl"), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	for _, kv := range kvs {
		wall := time.Now()
		mlx.ResetPeakMemory()
		res, usage, err := tf.Generate(inkling2.GenerateOptions{
			Segments: segments, MaxTokens: o.maxNew, KV: kv, PrefillChunk: o.prefillChunk, ChunkScratchBytes: int64(o.chunkScratchMB * (1 << 20)),
			Progress: func(format string, args ...any) {
				fmt.Fprintf(os.Stderr, "  [%s] "+format+"\n", append([]any{kv}, args...)...)
			},
		})
		if err != nil {
			return fmt.Errorf("generate %s: %w", kv, err)
		}
		line, _ := json.Marshal(map[string]any{
			"time": time.Now().UTC().Format(time.RFC3339), "model": o.model, "input": o.generate, "kv": kv.String(),
			"answers": res, "kv_tiers": usage, "wall_s": time.Since(wall).Seconds(), "mlx_peak_mb": float64(mlx.PeakMemory()) / 1e6,
		})
		if _, err := f.Write(append(line, '\n')); err != nil {
			return err
		}
		fmt.Println(string(line))
	}
	return nil
}

func gb(b int64) float64 { return float64(b) / 1e9 }

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}
