# Real-weights sweeps, 2026-11-21 (synthetic prompts, temperature 0, num_ctx 2048, guarded launcher)

## Sweep 1 (think on for "code" only; small caps -> hidden thinking used up the caps on the other prompts)
| budget | mode | hit | experts read/token | decode tok/s | output |
|---|---|---|---|---|---|
| 1500 | exact | 70% | 115 | 6.1-6.6 | correct (same as 2500 exact) |
| 1500 | fast (substitute) | 74% | promotions | 19.5 | broken (19% routing mass missed) |
| 2500 | exact | 81% | 72 | 8.2-8.9 | correct, identical to 1500 exact |
| 2500 | fast (substitute) | 85% | promotions | 19.1-19.4 | broken ("con con"), 11% mass missed |

## Sweep 2 (2500 MB, think on, caps 500/300/300)
| mode / policy | hit | missed routing mass | decode tok/s | output |
|---|---|---|---|---|
| exact | 82.5% | 0 | 8.1-8.7 | correct: Fibonacci, $8, sensible thinking |
| fast drop | 79.8% | 15.9% | 18.3-19.3 | broken: repeats the prompt, no thinking block |
| fast drop-renorm | 84.5% | 11.8% | 18.9-19.5 | broken: "1.1.1.1", "con con" |

Conclusion: missing 11-19% of routing mass at every one of the 48 MoE visits per token destroys the model.
Fast mode is not usable at these budgets; next is a threshold mode (fetch only misses that carry weight),
calibrated by teacher-forced KLD vs exact.
`think:false` is not a bug: Inkling still thinks at effort "none" and the parser hides it.

## Routing patterns (exact traces, 2 x ~1.5k tokens, synthetic texts; `trace-analysis.txt`)
- Flat weights: mean top-1 0.24 ... top-8 0.066; ~6.9 experts for 90% of a token's mass. Dropping is costly.
- Strong temporal reuse: P(e at t+1 | e at t) 0.41 (random 0.06); 45% of uses reuse distance 1, 78% <= 8 tokens.
  Working set 16 tokens ~3.5 GB, 64 tokens ~5.4 GB, 256 tokens ~6.3 GB (all layers).
- Loop passes share experts: p0-p1 overlap 0.59, p1-p2 0.57, p0-p2 0.45 (same bank, reuse is free).
- Cross-layer predictability: co-occurrence of visit v predicts visit v+1: recall@16 0.61 (mass 0.65) vs 0.32
  frequency baseline -> exactness-preserving prefetch of the next visit's likely experts.
- Hot sets move between texts: top-16 Jaccard 0.19 between halves -> adaptive refill beats a static plan.

## What-if replay (eval trace, calib trace for plans; `whatif.txt`, `whatif.jsonl`)
Exact fetches/token, adaptive LRU: 1.5 GB 104 | 2.5 GB 67 | 4 GB 39 | 5.5 GB 25 (static sets 2-3x worse).
At 2.5 GB: weight 0.05 -> 59 fetches (0.7% mass dropped/visit); weight 0.08 -> 41 (3.5%); rank 7 -> 56 (1.5%).

## KLD sweep (teacher-forced, eval_text 1,528 tokens, 2 GB budget, exact reference; runs/kld-eval/results.jsonl)
| policy | mean KLD | p95 | top-1 | dNLL | fetch/t | ms/t |
|---|---|---|---|---|---|---|
| weight 0.03 | 0.0018 | 0.008 | 99.1% | -0.003 | 81 | 153 |
| weight 0.05 | 0.0033 | 0.012 | 98.2% | -0.004 | 73 | 145 |
| weight 0.065 | 0.0043 | 0.017 | 98.6% | -0.007 | 64 | 134 |
| weight 0.08 | 0.0058 | 0.024 | 98.2% | -0.001 | 52 | 124 |
| weight 0.1 | 0.0108 | 0.045 | 97.3% | +0.006 | 37 | 112 |
| mass 0.03 / 0.06 / 0.1 | 0.0021 / 0.0032 / 0.0052 | | | | 82 / 73 / 57 | 152 / 146 / 128 |
| rank 7 / 6 | 0.0044 / 0.0062 | | | | 69 / 56 | 139 / 128 |
| weight 0.05 / 0.08 renorm | 0.0042 / 0.0090 | | | | 73 / 53 | 143 / 123 |
Default set to threshold weight 0.08 (knee). Renormalisation hurts. First attempt aborted: uncapped MLX buffer
cache -> critical pressure; fixed with a 512 MB cap (OLLAMA_INKLING_MLX_CACHE_MB).

## Prefetch on real weights (1.5 GB budget, threshold weight 0.08, eval_text, cooc warm-started from calib)
| prefetch | ms/token | read wait ms/token | recall | prefetch reads/t | staged hits/t | wasted/t |
|---|---|---|---|---|---|---|
| off | 139 | 50.8 | - | 0 | 0 | 0 |
| router 8 | 120 | 30.4 | 75% | 92 | 49 | 45 |
| router 16 | 132 | 30.9 | 89% | 182 | 57 | 130 |
| cooc 8 | 138 | 47.5 | 39% | 80 | 25 | 55 |
| cooc 16 | 149 | 49.0 | 61% | 177 | 39 | 144 |
| both 8 | 123 | 30.9 | - | 126 | 51 | 78 |
KLD identical in every row (0.0062). Exact + router 8: KLD 0, top-1 100% -> bit-identical on real weights
(141 ms/token, 104 fetched/token). Default set to router look-ahead, N 8. Skipped (user's call, for time):
both 16, exact with the other settings.

## Tiered KV, first real run (2026-11-21): blocked by prefill memory
8K context, 1.2 GB expert budget, tiered (q8@1024, q4@3072, floor 4/3): both runs aborted by the watchdog
(critical > 5 s) 2-3 s into the FIRST 1,024-token prefill chunk, before any tiering. Long prefill on real
weights had never run before (earlier real runs: short prompts or single-token teacher forcing). Suspects,
not yet verified: lazy graph keeps the whole chunk forward alive (expert segments loaded for prefill across
48 visits; base-M5 dense fp32 attention-bias fallback ~0.8 GB per global visit at 8K x 1024). Fix first:
per-visit eval barriers / memory accounting in long prefill, chunk sizing in the runner too.

## Prefill memory fixed (2026-11-21)
- Cause: one function scope for all 48 visits while the expert cache evaluates inside each visit -> every
  visit's evaluated intermediates held until the forward ended (+1.16 GB per visit at a 1,024-token chunk).
  Fix `890b5b3`: per-visit function scopes; routing deltas attached to the expert cache's held scope.
- Runner: position-aware prefill chunks via an optional model hook; Inkling caps chunks on devices without the
  fused relative-attention prefill kernel (base M5) so dense attention buffers stay ~512 MB
  (OLLAMA_INKLING_PREFILL_SCRATCH_MB): 1,024 tokens at offset 0, 256 at 4K, 64 at 16K+.
- Real server check (1.2 GB budget, threshold default, router prefetch): 8,796-token prompt prefilled in 94 s
  (94 tok/s), decode 8.1 tok/s, memory pressure normal for the whole run, correct answer.

## Tiered KV at 8K (1.2 GB budget, exact + router prefetch, tiers q8@1024, q4@3072, scored 768 positions)
| floor | KLD 1K-3K | KLD 3K+ | ppl change | global KV |
|---|---|---|---|---|
| bf16 ref | 0 | 0 | 0 | 268 MB |
| 4 | 0.0004 | 0.0008 | +0.04..+0.15% | 89 MB |
| 3 | 0.0004 | 0.0038 | +0.15..+0.21% | 79 MB |
Both pass the +1% perplexity gate; floor 4 preferred. Not run yet: needle recall, 32K (RAM). Reference tail mass
0.14 on this docs/code text, so KLD is a looser lower bound here; top-1 94-95%.

## Tiered KV phase 2: pinning on a real agent chat (2026-11-21)
`runs/chat_eval.jsonl` (32 messages, 7,223 tokens: system 141, user 260, assistant 658, tool 6,164), scored on
the assistant turns (147 positions), exact + router prefetch, 1.0 GB budget, tiers recent 256 / q8@512 / q4@1024,
floor 4. Reference and bf16 replay from the earlier run (runs/kld-chat-pin/ref.bin).
| KV | mean KLD | p99 | max | top-1 | ppl change | global KV | ms/token |
|---|---|---|---|---|---|---|---|
| bf16 | 0 | 0 | 0 | 100% | 0 | 243 MB | 164 |
| tiered | 0.00214 | 0.021 | 0.075 | 98.6% | -0.94% | 82 MB | 181 |
| tiered + pin system,user | 0.00191 | 0.021 | 0.074 | 98.6% | +0.01% | 89 MB | 191 |
Pinning cuts mean KLD 11% for 7 MB here (only ~400 of the 7.2K tokens are system/user; agent chats are mostly
tool output). Both pass. Floor 3 and the 32K needle test were skipped (user's call: needle needs ~9 GB free).
Tiered decode costs ~10-15% at 7K (dequantized runs per step); its gain is ~150 MB more room for experts.

## Thinking-only penalties and MTP on real weights (2026-11-21, `runs/think_mtp_eval.py`, `runs/think-mtp.jsonl`)
Server via guarded_serve.sh, 1.2 GB expert budget, greedy (temp 0, seed 7), num_predict 1000, three synthetic
prompts (trains: meeting time; boxes: mislabeled boxes; code: is_balanced). Threshold mode makes output depend on
which experts are resident, so runs on different servers/tags are not token-identical by design.

Penalties (46 tokens @ -2 inside thinking), thinking on, tag oq25e:
| prompt | markers / 100 thinking words, off -> on | thinking words, off -> on | outcome |
|---|---|---|---|
| trains | 2.31 -> 1.43 | 476 -> 491 (both hit the 1000-token cap) | - |
| boxes | 4.83 -> 4.89 | 663 -> 613 (both capped) | topic words ("wrong" labels, "or") dominate |
| code | 3.95 -> 2.37 | 557+ (capped, no answer) -> 169 | on: finished in 425 tokens with a correct function |
Identity outside thinking: a raw greedy completion that starts in `<|content_text|>` (exact tag, 80 tokens) is
byte-identical with penalties off (test server, 1.2 GB) and on (installed service, 1.5 GB) -> `runs/raw_identity.sh`.
Note: with think=false Inkling still writes a hidden thinking segment (the parser drops it; trains think-off took 851
tokens for a one-line answer), so the penalties also act there.

MTP (tag oq25e-mtp, DSpark block 8 with the runner's adaptive depth), same prompts, decode tok/s base -> mtp:
| prompt | think on | think off |
|---|---|---|
| trains | 9.89 -> 9.32 | 9.75 -> 9.64 |
| boxes | 7.97 -> 8.11 | 7.36 -> 8.70 |
| code | 8.17 -> 9.18 | 8.46 -> 8.30 |
Mean 8.60 -> 8.88 tok/s (+3%, within noise). Acceptance 0.36-0.67 (first draft token ~0.78), accepted 0.34-1.63
tokens per round; the depth controller settles at 1-2 drafts. Why: verifying k rows costs 123 ms (plain) ->
204 (1 draft) -> 258 (2) -> 338 (3) -> 430 ms (7): each extra row routes to new experts that must come off the SSD.
MTP pays only with a much bigger resident expert set (or expert-aware drafting). Default stays threshold, no draft.

## Service budget 1.5 -> 2.5 GB (2026-11-22)
User report at 1.5 GB: a single-HTML-file request, 3,048-token prompt at 127 tok/s, 5,904 tokens generated at
7.20 tok/s (13m40s). Offline replay of the eval route trace, threshold weight 0.08 (`trace_tools.py simulate`):
| budget | hit | fetched/token | MB read/token | dropped mass/token | est. ms/token |
|---|---|---|---|---|---|
| 1500 | 0.713 | 68.1 | 187 | 2.40 | 117 |
| 2000 | 0.771 | 52.4 | 144 | 2.00 | 109 |
| 2500 | 0.814 | 40.8 | 111 | 1.69 | 102 |
| 3000 | 0.847 | 32.5 | 88 | 1.45 | 98 |
Service and studio launcher now default to 2500 MB (-40% SSD reads, less dropped routing mass; rough model ~13%
faster). Not measured live yet (only ~6.3 GB reclaimable at the time).
