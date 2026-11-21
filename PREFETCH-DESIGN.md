# Next-visit expert prefetch: design (2026-11-21; built, uncommitted: `expert_prefetch.go`, see INKLING.md)

Goal: hide SSD read latency without changing routing or results (logits must stay bit-identical with prefetch
off vs on, in exact and threshold modes). Evidence: `runs/NOTES-sweeps.md` (visit v's experts predict 61% of
visit v+1's within a top-16 guess by co-occurrence; ~80 misses/token at a 2 GB budget; exact ~155 ms/token,
threshold weight 0.08 ~124 ms/token).

## Predictors (env `OLLAMA_INKLING_PREFETCH=off|router|cooc|both`, `_N` default 16, `_DEPTH` default 1)
- **router**: inside visit v's MoE step, before the CPU sync the visit already does (`exactForward` reads ids
  with `indices.AsType(...).Ints()`, `thresholdForward` does `mlx.Eval(idArray, weightArray)`), compute
  `Router_{v+1}(modelRMS(ffnInput_v, FeedForwardNorm_{v+1}))` -> sigmoid + bias -> mean over rows -> one score
  per expert, and add it to the same Eval (no extra sync). Needs a side channel for the un-normalised
  `ffnInput` from `decoderLayer.forward` and the visit index from `Forward`. Earliest cheap point: v's output
  exists only after its MoE runs, which would be read at v+1's own sync (too late).
- **cooc**: online counts per (visit v, v+d), updated from the true routing at synced visits; score = sum over
  v's chosen experts of P(b|a) (as `trace_tools.py crosslayer` measured); decay every ~128 tokens; ~3 MB per
  depth step. Optional warm start file (`OLLAMA_INKLING_PREFETCH_COOC`, from a new `trace_tools.py cooc`).
- **both**: union ranked by reciprocal-rank fusion, capped at N.
- Fully resident layers never sync, so they neither predict nor update cooc.
- "top-N" = each predictor's top-N over all experts, minus residents. Watch wasted reads: N=16 may read 4-5x
  more than needed; also measure N=8.

## Staging and overlap
- `expertStore` gets a low-priority prefetch queue; readers always serve on-demand reads first. An on-demand
  request takes over a still-queued prefetch of the same expert (one read, no duplicate); a running read is
  waited for. Queued prefetches for visits already run are cancelled.
- Host-side LRU staging pool keyed by (layer, expert), `OLLAMA_INKLING_PREFETCH_MB` (default 128, used + free
  buffers). An entry leaves the pool when written into a slot, so a later eviction always re-reads.
  `setPolicy` and `Close` cancel/wait reads and clear pool + cooc.
- Order per visit: sync v -> queue prefetch reads for v+1 -> read v's own misses -> enqueue v's MoE and v+1's
  attention; GPU runs them at v+1's sync while the reads proceed.
- Only staged experts that are actually needed get written to GPU slots. Phase 2 (later, if staging recall is
  high): speculative slot writes right after a visit's own writes, into its LRU slots (needs bank idle +
  stream sync, may evict useful experts).

## Stats and tools
`ExpertCacheStats`, KLD JSON/summary, debug logs: predicted per visit, prefetch reads, staged hits, wasted
reads, recall per predictor (misses and routing mass), MB read per token, read-wait time per token.
`inkling-kld -prefetch off,router,cooc,both` runs each policy with each setting against the shared reference.

## Build order and tests
1. `expert_prefetch.go` + store priority queue. 2. Bit-identical tests (helpers `newCacheFixture`, `f.cached`,
`runPrompt`, `loadTiny`; tiny model = 6 layers, 8 experts, top-2, 10 visits) for exact + threshold, prefill,
decode, loop core. 3. Staging churn test (tiny pool, random prompts, no stale bytes, in-flight dedup).
4. Router recall vs CPU recomputation. 5. Latency benchmark with injected delay in `expertStore.read`
(N 3-4, cooc warmed on a repeated prompt). 6. Stats + KLD `-prefetch` flag + `trace_tools.py cooc`.
Then on real weights: `runs/inkling-kld -text runs/eval_text.txt -budget-mb 2000 -out runs/kld-eval
-ref runs/kld-eval/ref.bin -policies threshold:weight:0.08,exact -prefetch off,router,cooc,both`.

## Prior work (from the user's notes, 2026-11-21; from memory, not verified)
Router look-ahead = Mixtral offloading (Eliseev & Mazur 2023, LRU + speculative next-layer gate). Online
co-occurrence ~ MoE-Infinity (2024). Adaptive expert count ~ AdapMoE. Related: Pre-gated MoE (needs
fine-tuning), ProMoE / ExpertFlow / SiDA-MoE (learned predictors), LLM in a Flash and PowerInfer (hot/cold
weights from flash). Follow-up idea: HOBBIT-style low-bit fallback experts for low-weight misses instead of
dropping them. Caveat here: experts are already ~2.5 bpw, so 1-bit copies with g64 scales are ~1.5 bpw,
~4.8 GB for all 3,072 experts (does not fit beside the bank under the 8.5 GB cap); a subset (the most often
dropped experts) or a shared low-rank fallback could be tested with the KLD tool.
