# Inkling-2-Mini in the Ollama fork: findings (2026-11-21)

Fork: `ollama-inkling/` at tag v0.40.17, branch `inkling-ssd`. Model: `~/models/Inkling-2-Mini-oQ2.5e-mtp`
(mlx-community, made by oMLX v0.8.1 "oQ", all files sha256-checked against the Hub).

## Model sizes (oQ2.5e, measured from the safetensors headers)
- Experts: 8.45 GB in all; 128 experts x 24 layers = 3,072. Per expert 2.49 MB (2-bit layers 3-5, 20, 22)
  or 2.82 MB (mixed 2/3-bit, the other 19 layers). Per layer 319-361 MB.
- Everything else (text): 1.82 GB (attention, embedding and lm_head 8-bit g64, norms, router fp32).
  Vision tower 0.64 GB bf16, never loaded. `mtp.safetensors` 636 MB bf16 (same bytes as the oQ3e repo's).
- RAM cap 8.5 GB total (user, 2026-11-20; kept 2026-11-21) -> roughly 2,150 experts resident (~70%),
  vs ~1,650 (~54%) for oQ3e.

## What stock v0.40.17 supports
- `mlxrunner/model/inkling2/` reads only the publisher layout (`model.llm.*`): experts as NVFP4
  (`*_weight`, `_scale`, `_amax`, `_outer_scale_denominator`), MXFP8 or plain bf16. No affine experts,
  no mlx-community names. `experts.go` has fast NVFP4 paths (GatherNVFP4QMV/QMM, compiled epilogue).
- Draft/MTP path exists: `draft.go`, `mlxrunner/mtp.go`, `speculate*.go`.
- Generic affine support exists in `mlxrunner/nn` (QuantizedLinear, QuantizedEmbedding) and other MoE
  models use `mlx.GatherQMM` with affine.

## oQ layout -> publisher layout (from omlx v0.8.1 `omlx/patches/inkling2/oq_layout.py`, `loader.py`)
All steps are invertible (concat / reshape / transpose / cast), then oQ quantizes affine (g64).
- `model.embed.*` = `model.llm.embed` (8-bit), `lm_head.*` = `model.llm.unembed` (6-bit), `model.norm`,
  `model.embed_norm`, `model.final_input.query` = `attn_res.output_query` (fp32, [1,H]).
- `model.layers.{i}.attn_input.query` = `attn_res.attn_queries.{i-1}`; `mlp_input.query` = `mlp_queries.{i}`.
- Local (sliding) layers: `attn.in_proj` = rows concat [wq_du, wk_dv, wv_dv, wr_du, gate_attn, attn_sink_proj];
  `attn.k_conv` / `v_conv` = k/v_sconv.weight reshaped [-1, kernel]; `attn_norm`.
- Global layers (5, 11, 17, 23): `attn.q_proj` = [wq_du, wr_du, gate_attn, attn_sink_proj];
  `attn.k_proj` = [wk_dv, k_sconv.weight_proj]; `attn.v_proj` = [wv_dv, v_sconv.weight_proj];
  `attn.k_static` / `v_static` = static_w; q/k/v_input_norm.
- All layers: `attn.o_proj` = wo_ud; `attn.q_scale` / `r_scale` = q_l2_clip.scale / rel_l2_clip.scale;
  `attn.rel_proj` = rel_logits_proj.proj; `attn_conv` / `mlp_conv` = sconv weights [H, kernel];
  `mlp.router_weight` / `router_bias` = mlp.gate.weight / bias (fp32); experts `w13` / `w2` (row order
  unchanged, so gate/up stay interleaved even/odd).
- Core layers 6-17: `loop_down` = stack over (attn, k, v, mlp) of down [r, 2H] -> [2, H, r];
  `loop_gain_forget` = stack of concat[gain.T, forget.T] ([r, 2H]); `loop_message.query` = rows
  [q[2i], kv[2i], kv[2i+1], q[2i+1]].
- Splitting a quantized row-concat is exact: affine groups run along the input axis, so rows split cleanly.

## Plan changes this causes
- Step 2 grows: add an oQ-layout loader (`weights_oq.go`) plus an affine expert path (GatherQMM affine,
  2/3-bit g64, per-layer bits from config.json `quantization`). The NVFP4 fast paths stay for the library model.
- Reference for the identity test: oMLX's Inkling model (`omlx/patches/inkling2/model.py`), since it is
  the code that produced and runs this checkpoint. Installing it (or the mlx-lm PR branch) into a venv was
  blocked by the auto-mode classifier on 2026-11-21; needs the user's decision.

## Import test (2026-11-21, fork binary)
- `ollama create inkling2-mini:oq25e` with `FROM ~/models/Inkling-2-Mini-oQ2.5e-mtp` works on stock v0.40.17
  ("preserving source quantization", 886 tensor blobs + 6 json). NOTE: the CLI does safetensors imports
  itself, so OLLAMA_MODELS must be set for the CLI process, not only the server. This import went into the
  real store `~/.ollama/models` (manifest `manifests-v2/ollama.com/library/inkling2-mini/oq25e`).
- Stored form: one blob per quantized weight with `X.weight` (U32), `X.weight.scale`, `X.weight.bias`
  (BF16, g64); no per-tensor metadata, bits come from shapes. Examples: experts w13 [128,2304,144] = 2-bit,
  w2 [128,2304,72] = 2-bit (layer 3); attn.in_proj [8600,576] = 8-bit; embed / lm_head [201024,576] = 8-bit.
- `mtp.safetensors` was NOT imported (0 draft tensors). Vision tensors were (422), loader must skip them.

## SSD expert cache (Step 3, 2026-11-21, uncommitted)
oQ checkpoints only; the publisher NVFP4 path is unchanged (cache never on). Code:
`mlxrunner/model/inkling2/expert_{config,store,cache,slots}.go`, `expert_nocache_{darwin,other}.go`,
helpers in `mlx/host_update.go` (FromBytes, Depends, Available, Bytes, DataPointer).
- **On/off:** enabled when `OLLAMA_INKLING_EXPERT_BUDGET_MB` (total MB of resident experts, all layers) is set,
  or when the plan has `budget_mb`. Off otherwise: all experts load into RAM as before.
- **Load:** the expert banks (`model.layers.N.mlp.experts.{w13,w2}.weight` + `.scale` / `.bias`) are added to
  `SkippedTensorNames()`. The cache opens their blobs itself (offsets from the safetensors header), reads with
  `ReadAt` (pread) on files opened once with `F_NOCACHE` (macOS), through a reader pool
  (`OLLAMA_INKLING_EXPERT_READERS`, default 4). Per layer one slot bank per tensor ([S_l, rows, ...]) plus an
  expert->slot map, both on the GPU and in Go; a core layer's bank serves its 3 passes. All slots are filled at
  load (pinned, then warm, then ids in order). Final slot counts and MB are logged at INFO.
- **Mode:** `OLLAMA_INKLING_EXPERT_MODE=exact|fast`, else Modelfile `PARAMETER expert_mode exact|fast`
  (new `api.Options.ExpertMode`, read from the model's params layer at load; per-request values do nothing),
  else `fast`.
  - `exact`: model routing; per layer visit the chosen ids are read on the CPU, missing experts are read and
    written into LRU unpinned slots, then the gather runs on slot ids. Visits needing more experts than the
    unpinned slots (prefill) run in segments; each route is computed by the same kernel as in the full model
    (sorted gathers are padded so MLX keeps its sorted kernel) and summed in the original order. Logits are bit
    identical to the cache-off model (tests). Fully resident layers never sync.
  - `fast`: forwards with <= `OLLAMA_INKLING_EXPERT_FAST_TOKENS` (default 8) tokens per sequence route top-k among
    resident experts (selection + 0/-inf mask, weights renormalised by the model's formula); the true top-k is
    computed alongside and per-expert route / miss counts and mass go to GPU arrays tied to the output with
    `mlx.depends` (no sync). Between tokens the finished counters are read; an EMA of routing mass (decay 0.9)
    picks experts to promote (must beat the weakest unpinned resident by 25%), at most
    `OLLAMA_INKLING_EXPERT_PROMOTE` (default 4) reads started per token. Finished reads are installed in batches
    (4 reads, or one 8 forwards old) after one stream sync. Longer forwards (prefill) route exactly.
- **In-place slot writes (spike, M5, `expert_spike_test.go`, INKLING_SPIKE=1 for a 360 MB bank):** SliceUpdate
  + Set on a bank nothing else holds updates in place: 0.25-0.5 ms per 2.81 MB expert (host bytes -> slot,
  incl. eval). With a second handle, an unevaluated graph or an in-flight GPU read on the bank, MLX copies the
  whole bank: 6-10 ms and +362 MB peak per write (16-slot chunks: ~1 ms, +48 MB). Writing right after the
  bank's last reader completes still copies sometimes (up to ~40% of writes), because the finished command buffer
  releases the bank slightly later; after `Stream.Synchronize()` 0 of 256 writes copied. So: one bank per
  tensor (no chunks), and every slot write waits for the bank's last reader and syncs the stream first
  (tests count buffer moves via DataPointer: 0).
- **SSD reads (`expert_read_bench_test.go`, 299 MB file written and read with F_NOCACHE, 2.82 MB expert in 6
  ranges):** 1 reader 1.17 ms median per expert (~2.4 GB/s); 4 readers 0.53 ms per expert (~5.3 GB/s);
  8 readers 0.40-0.45 ms (~6.3-7.0 GB/s).
- **Budget:** slots per layer proportional to plan `slots` (weights), else to visits per token (core layers 3x);
  each layer gets top-k..128 slots; the budget must cover top-k slots per layer.
- **plan.json** (`~/.ollama/inkling/plan.json` or `OLLAMA_INKLING_EXPERT_PLAN`):
  `{"version":1, "experts":128, "budget_mb":6000, "layers":[{"layer":0, "slots":40, "pinned":[3,17], "warm":[5]}]}`.
  `experts` and `budget_mb` optional; `slots` are relative weights; `pinned` experts are loaded at load and never
  evicted (at most slots-1 in a partly resident layer); `warm` fill the remaining slots at load.
- **Route log:** `OLLAMA_INKLING_ROUTE_LOG=<path>` appends one JSON line every
  `OLLAMA_INKLING_ROUTE_LOG_EVERY` tokens (default 64): `{"time","mode","tokens","forwards","visits":[{"layer",
  "pass","count":[128],"mass":[128]}]}` (true routing: the model's choice, also in fast mode). The runner process
  is killed at unload, so the last partial interval is lost (a flush runs in `expertCache.Close`, which nothing
  in the runner calls yet).
- **Stats:** `targetModel.ExpertCacheStats()` (hit rate, routes, misses, miss mass, loads, MB read, slot bytes,
  syncs); logged at DEBUG every 64 forwards.

## First real-weights runs (2026-11-21, 600 MB expert budget = 217 slots, 7% of experts; num_ctx 1024)
RAM gate allowed only ~3.3 GB (5.8 GB reclaimable with other apps open), so the budget was the minimum.
| mode | decode tok/s | prefill tok/s | hit rate | experts read / token | quality |
|---|---|---|---|---|---|
| exact | 4.2-4.4 | 6-10 | 49% | ~195 (~550 MB) | correct, coherent reasoning (Fibonacci, Paris) |
| fast | 18.8 | 11.5 | 43% of routes; 45% of routing mass missed | promotions only | broken: empty output |
- Load 2.9 s. Pressure stayed normal in exact mode, went to "warning" in fast mode; no watchdog trip.
- The first import had `TEMPLATE {{ .Prompt }}`; tags were recreated with `RENDERER inkling2` / `PARSER inkling2`
  (`inkling2-mini:oq25e` = fast default, `inkling2-mini:oq25e-exact`). Env `OLLAMA_INKLING_EXPERT_MODE` overrides the tag.
- Next: larger budgets need more free RAM (quit other apps); calibrate (route log) to build plan.json; fast mode
  must be gated on miss mass.

## Threshold mode, route trace, KLD tool (2026-11-21, uncommitted, tests on the tiny oQ model only)
- **Threshold mode** `OLLAMA_INKLING_EXPERT_MODE=threshold` (or `PARAMETER expert_mode threshold`): the exact path
  (true top-k, per-layer sync, LRU refill, segments), but per token row a chosen expert that is not resident is read
  only if `OLLAMA_INKLING_THRESHOLD_RULE` says so, else its route is dropped (weight 0, slot 0, as fast `drop`). Weights
  are the model's normalized top-k weights (softmax over the chosen experts, before route_scale; sum 1).
  `weight`: fetch iff w >= tau; `mass`: fetch heaviest missing first until resident+fetched mass >= 1-tau;
  `rank`: fetch iff rank < r. `OLLAMA_INKLING_THRESHOLD` = tau or r (default `weight` 0.05, a placeholder);
  `OLLAMA_INKLING_THRESHOLD_RENORM=1` rescales kept weights as drop-renorm. A visit reads the union of its rows' kept
  experts. Applies to every forward (prefill too). Tests: tau 0 / r >= k is bit identical to the resident model
  (decode, short and grouped/segmented prefill); tau 1 / r 0 is bit identical to fast drop (and drop-renorm) without
  promotions. Stats: `loads_per_token` (fetched), `dropped_per_token`, `dropped_mass_per_token` (sum over 48 visits).
- **Route trace** `OLLAMA_INKLING_ROUTE_TRACE=<path>`: binary, one 60-byte record per (token row, MoE visit); format in
  `route_trace.go` (header 32 + 4*layers bytes incl. per-layer expert bytes). True top-k heaviest first, normalized
  weights, resident and kept bits, seq/pos/forward. Appends to an existing file of the same model; flushed every
  forward. Forces a CPU read per visit where none happens otherwise (fully resident layers, fast mode).
- **`runs/trace_tools.py`** (stdlib): `summary`, `concentration`, `locality`, `loop`, `crosslayer`, `skew`, `all`,
  `simulate` (replay against a resident set: plan.json / ids / hot set by mass from `--calib`; policies exact, drop,
  weight:, mass:, rank:; refill lru (runner) / lfu / static; budgets via the runner's allocateSlots), `plan` (greedy
  mass-per-byte slots, pinned + warm). The replay reproduces the runner's loads, drops, dropped mass and hit rate exactly
  on tiny decode traces (test `TestRouteTraceToolsReplay`); it assumes routing does not change under the policy.
- **`cmd/inkling-kld`** (`go build -o runs/inkling-kld ./cmd/inkling-kld`, run from the repo root): loads via
  model.Open / model.New / `model.LoadManifestTensors` (moved from the runner, same code) / LoadWeights; RAM gate
  (hw.memsize - vm_stat wired/anonymous/compressor >= weights + budget + KV + scratch 0.8 GB + margin 2.5 GB; refuses
  at pressure >= warning) and a watchdog exiting at pressure 4. Teacher-forced decode steps, exact reference first
  (top-256 float32 log-probs + tail per position, 2 KB/position; `-topk 0` = full vocabulary), reused when tokens and
  settings match; each policy starts from the load-time slots (`SetExpertPolicy` resets banks and counters).
  Output: `<out>/results.jsonl` + table. KLD = KL(exact || policy) over top-256 + one tail bucket (a lower bound,
  exact when the tail is tiny; `ref_tail_mass_mean` reports it).

## Next-visit expert prefetch (2026-11-21, uncommitted, tiny-model tests only; design: PREFETCH-DESIGN.md)
- Code: `expert_prefetch.go` (predictors, staging pool, cooc table, stats), store priority queue in `expert_store.go`.
  Exact and threshold modes only. Env: `OLLAMA_INKLING_PREFETCH=off|router|cooc|both` (default both), `_N` 16,
  `_DEPTH` 1, `_MB` 128 (staging pool, all its buffers), `_COOC` warm start from
  `python3 -I runs/trace_tools.py cooc <trace> --depth 1 --out cooc.json`. Cooc counts halve every 128 tokens.
- Prefetch never changes residency or threshold decisions (a staged expert is still a miss and is written to a slot only
  when the visit needs it), so logits are bit identical to prefetch off (tests). Router look-ahead scores and the routing
  weights are evaluated in the visit's existing sync. Readers serve on-demand reads first and run at most readers-1
  prefetch reads at once; an on-demand read takes over a queued prefetch of the same expert or waits for a running one;
  queued prefetches for visits already run, and all queued at a new forward, are cancelled.
- Stats (`ExpertCacheStats.ReadWait`, `.PrefetchStats`; KLD JSON): read wait, prefetch reads/MB, staged hits (finished,
  in flight, taken over), wasted reads (left the pool unused), pool-full skips, predicted per visit, recall of the read
  misses per predictor (count, mass). `inkling-kld -prefetch off,router,cooc,both -prefetch-n 8,16` runs every policy once
  per setting (reference without prefetch); `-prefetch-depth`, `-prefetch-cooc`, `-prefetch-mb`.
- Tiny-model benchmark (`INKLING_PREFETCH_BENCH=1 go test -run TestPrefetchLatency -v`, 2 ms per read, 3 slots, cooc
  warmed on the same prompt): exact 72.9 ms/token off -> 26.1 both:3, 19.5 both:4:2; read wait 16.8 -> 4.3 / 2.5 ms/token.
  Real-weights numbers are still to be measured.
