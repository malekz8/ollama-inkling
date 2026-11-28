# Inkling to 20 tok/s (2026-11-27)

Plan: `~/.claude/plans/magical-foraging-lagoon-of-b15d5343-aaaf-4648-8b4f-81f4555cf75c.md`.

**User's rules for this push:**
- Main number with normal apps open; budget follows RAM; also report a Chrome-closed number.
- Loss allowed up to ppl ≤ +1.5% vs exact for the whole stack, plus GSM8K 30.
- Ask before every service reinstall.

All teacher-forced runs: `runs/inkling-kld -text runs/eval_text.txt -budget-mb 2000 -chunk-scratch-mb 128 -margin-gb 2.0 -ref runs/kld-oq4e/ref.bin`. That is 1,528 positions with router prefetch N 4. Chrome was closed for these runs (reclaimable ~9.4 GB).

## Baseline (HEAD `4556d21`, `runs/kld-20t-base`)

| ms/token | read wait | GPU at syncs | host | fetches/t | KLD | ppl |
|---|---|---|---|---|---|---|
| 128.9 | 52.0 | 61.5 | 1.8 | 78.6 | 0.016464 | +1.13% |

- read_mb 390/token in ~52 ms of waiting (~7.5 GB/s).
- Prefetch recall 47% (27 staged + 9 in-flight hits per token, 8 wasted).

## 1. Overlap misses with GPU work (`1170e3f`, `OLLAMA_INKLING_OVERLAP`, on)

**Change:** after the routing sync, a decode visit queues its resident routes, then reads the misses into victim slots without waiting for the bank, then runs the rest.

**Result (`runs/kld-20t-overlap`):** bit-identical on real weights. KLD 0.016464196113582047 and fetched/dropped counts are the same as the baseline.

| | ms/token | read wait | GPU at syncs |
|---|---|---|---|
| baseline | 128.9 | 52.0 | 61.5 |
| overlap | 126.8 | 52.4 | 56.0 |

Only −2 ms: the GPU work moved into the read wait, and the read wait itself did not move.

## Per-visit read stats (new in inkling-kld: `visit_read_wait_ms_per_token`, `visit_loads_per_token`, `visit_prefetched_per_token`)

| group | loads/visit | prefetched | read wait/visit | read wait in all |
|---|---|---|---|---|
| prelude v0-5 | 3.41 | 56% | 1.75 ms | 10.5 ms |
| core pass 0 | 1.33 | 42% | 0.94 | 11.3 |
| core pass 1 | 1.01 | 32% | 0.83 | 10.0 |
| core pass 2 | 1.16 | 34% | 0.94 | 11.2 |
| coda v42-47 | 2.67 | 58% | 1.56 | 9.4 |

- v0 gets no prefetch (nothing runs before it in a token): 3.8 loads, 3.2 ms wait.
- **User's observation confirmed:** the once-visited layers read 2.5-3x more per visit and hold ~20 of the 52 ms of read wait.
- **The slot split is not the cause:** prelude and coda layers get 9 slots, core layers 28-29 (`allocateSlots` weights by visits).
  - `runs/slot_alloc.py` replays each layer alone over `runs/trace-oq4e-1g.bin` and searches the best split. The replay matches the real run: 78.3 predicted vs 78.6 measured fetches/token.
  - The best split for 2 GB reaches only 77.5 (−1%). The visit-weighted split is already near optimal.
  - In a prelude layer an extra slot saves ~0.08 fetches/token; in a core layer (three visits) it saves more.

**Read latency, not read count:** core visits wait ~0.9 ms for ~1 expert. One expert is read by one reader as six sequential preads (queue depth 1), so a lone miss does not use the SSD's parallelism. Next: chunked on-demand reads.

## 2. Chunked on-demand reads (`0364d38`, `OLLAMA_INKLING_READ_CHUNK_KB` 1024, on)

On-demand expert reads are split into ~1 MB jobs that all readers share. Prefetch reads stay whole, at most 3 at once.
- **SSD probe** (`F_NOCACHE`, random 4.5 MB experts): 1.18 ms whole vs 0.85 ms chunked. 4 readers reading whole experts reach 7.6 GB/s.
- **Bit-identical on real weights:** same KLD to the last digit, same fetch and drop counts.

| | ms/token | read wait | GPU at syncs |
|---|---|---|---|
| overlap, whole reads | 126.8 | 52.4 | 56.0 |
| chunked, 4 readers | 115.6 | 42.5 | 54.6 |
| chunked, 8 readers (now the default) | 113.8 | 41.0 | 54.5 |

## 3. Fused attention below the split threshold (`cdb08a1`, `OLLAMA_INKLING_ATTN_SHORT`, on)

The local windows and short global histories now run the split relative-attention kernel instead of the FP32-history fallback.
- **Bit-identical:** with the FP32 query it matches MLX's SDPA bit for bit (`mlx` `TestRelativeAttentionShortWindow`). On real weights the KLD is the same to the last digit.
- **Speed:** 113.8 → **110.8 ms/token**.

**Lossless total today: 128.9 → 110.8 ms/token at 2 GB (−14%), plain decode ~7.8 → ~9.0 tok/s.** Not yet measured end to end with the drafter.

**GPU probe** (`MLX_BW_PROBE=1 go test -run TestBandwidthProbe ./mlx/`):
- 8-bit 3072×2304 projection, batch 1, in a dependent chain: 0.067 ms each (112 GB/s).
- 4-bit: 0.041 ms each.

## 4. Taus for the non-looped layers (user's idea), partial

Both rows ran at 2 GB before the chunked reads. The first sweep was stopped after 2 of 7 policies to switch to the new read path; the rerun (`runs/kld-20t-tau2`) was stopped by the user's pause before any policy finished.

| policy | ms/t (old read path) | fetches/t | KLD | ppl vs exact |
|---|---|---|---|---|
| weight:0.08 (today) | 126.8 | 78.6 | 0.0165 | +1.13% |
| +v0-5=0.12 | 129.7 | 70.3 | 0.0162 | +0.83% |
| +v0-5=0.16 | 124.4 | 65.9 | 0.0197 | +0.52% |

Raising the prelude cuts fetches 11-16% while ppl improves (KLD rises at 0.16). It is a strong candidate for the lossy stack, inside the user's ≤ +1.5% ppl rule.

## 5. Taus for prelude and coda on the new read path (`runs/kld-20t-tau2`, `-tau3`)

2 GB, eval_text, against the exact reference. All rows have overlap, chunked reads and short-window attention on.

| policy | ms/t | read wait | fetches/t | KLD | ppl |
|---|---|---|---|---|---|
| weight:0.08 (today) | 110.8 | 40.9 | 78.6 | 0.0165 | +1.13% |
| +v0-5=0.16 | 107.6 | 36.3 | 65.9 | 0.0197 | +0.52% |
| +v0-5=0.24 | 106.0 | 36.0 | 62.3 | 0.0407 | +3.32% |
| +v0-5=0.16+v42-47=0.10 | 111.2 | 38.1 | 61.4 | 0.0219 | +0.80% |
| **+v0-5=0.16+v42-47=0.12** | **101.3** | 32.1 | 58.3 | 0.0251 | **+1.05%** |
| +v0-5=0.20+v42-47=0.12 | 102.9 | 31.9 | 56.1 | 0.0333 | +1.86% |
| weight:0.1+v0-5=0.16+v42-47=0.12 | 95.3 | 24.6 | 45.7 | 0.0299 | +2.45% |

- **Chosen stack:** `weight:0.08+v0-5=0.16+v42-47=0.12`, i.e. `OLLAMA_INKLING_THRESHOLD_VISITS=v0-5=0.16+v42-47=0.12`. It is inside the +1.5% rule.
- Prelude above 0.16 breaks quality fast; so does a core τ of 0.1.
- Single ms/t points vary by ±3 ms with the text.

## 6. Drafter verify cost (block 3 = 4 rows, every draft accepted, teacher-forced)

| draft rows | ms per verify | kept/verify | rough rows | KLD (kept) | ppl |
|---|---|---|---|---|---|
| draft0.15+rough0.2 | 175 | 3.79 | 5% | 0.049 | +6.1% |
| +share0.2 | 165 | 1.06 | 96% | 0.137 | +19% |
| +share0.35 | 165 | 1.03 | 98% | 0.311 | +67% |

- **The verify costs 1.73× a plain step (101 ms).** Most of the extra is SSD reads: read wait 71 vs 32 ms per forward. Draft rows fetch experts weighing ≥ 0.15. GPU wait is 66 vs 54 ms.
- **The share rule (`OLLAMA_INKLING_DRAFT_SHARE`, `92c33d8`, off) fails:** rows share too few experts, so almost all go rough. Keep it off.
- **Watch:** with every draft accepted, the kept draft rows sit at ppl +6.1% on top of the prelude/coda taus. In real speculation only accepted rows count, but the stack's quality with the drafter needs the GSM8K check. A lower rough cap (0.1) is the fallback.

## 7. Small kernels and budget

- **Custom NVFP4 gather QMV for every small decode gather** (`OLLAMA_INKLING_NVFP4_QMV`, `7064498`, off): bit-identical; 101.3 → 100.3 ms/t, within noise.
- **Budget follows free memory at load** (`OLLAMA_INKLING_EXPERT_BUDGET_MB=auto[:MIN-MAX]`, `d0d087d`):
  - default range 2000-5000 MB;
  - it takes reclaimable memory minus 2.5 GB for the rest of the model, 2 GB margin, pool and MLX cache.
- **Route-trace what-if:** 78 fetches/token at 2000 MB, 61 at 2750, 48 at 3500, 36 at 4500, 27 at 5500.

## 8. Prefetch depth and width, verify A/B, 1-row decode tile

**Prefetch** (2 GB, prelude/coda stack):

| setting | ms/t | recall | MB read/t |
|---|---|---|---|
| router:4:1 (default) | 101.3 | 0.47 | ~300 |
| router:4:2 | 105.4 | 0.55 | 391 |
| router:8:1 | 108.8 | 0.74 | 498 |
| router:8:2 | 115.0 | 0.79 | 640 |

The SSD is bandwidth-bound now. Extra guesses compete with needed reads, so the default stays.

**Verify A/B:**
- With OVERLAP on and off, the verify KLD is identical (no bug).
- With every switch from today off, the verify KLD is identical too: 247 ms per verify, against 193 with them on.

**`OLLAMA_INKLING_DECODE_TILE=1`** (`455e868`): single-row decode projections run unpadded.
- Probe: in_proj 0.32 → 0.245 ms per visit.
- A merged in_proj matmul is not bitwise on the 8-row tile and adds nothing at one row.

| 1-row tile | ms/t | KLD | ppl |
|---|---|---|---|
| 2 GB, weight:0.08 | 110.8 → 104.1 | 0.0165 → 0.0134 | +1.13% → +0.98% |
| 2 GB, prelude/coda stack | 101.3 → 95.5 | 0.0251 → 0.0244 | +1.05% → +2.08% |
| 5 GB, weight:0.08 | 84.5 | 0.0131 | +0.92% |
| 5 GB, prelude/coda stack | 74.8 | 0.0195 | +2.68% |
| 5 GB, core 0.1 + prelude/coda | 76.5 | 0.0216 | +2.34% |
| 5 GB, core 0.12 + prelude 0.2 + coda 0.12 | 73.3 | 0.0255 | +2.43% |

ppl vs exact moves against KLD in these rows: it is the noisier of the two here.

## 9. Real chat through a scratch server (`runs/chat_bench.py`)

- **Setup:** drafter on (`oq4e-mtp`), greedy, 4 synthetic prompts, 400 tokens. tok/s is the server's `eval_count / eval_duration`.
- **Conditions:** Chrome closed, context 8192. "Fast" = prelude/coda taus + 1-row tile.

| setting | effort none | effort high |
|---|---|---|
| 11-23 service (2,750 MB) | 10.7 | 11.2 |
| fast, 2000 MB | 15.2 | 16.0 |
| fast, 4000 MB | 16.8 | 18.6 |
| fast, auto (picked 5000 MB) | **19.3** | **19.5** |
| fast, auto, DRAFT_TAU 0.1 | 16.8 (cold cache) | 20.0 |
| same, warm repeat | 17.8 | 18.9 |

- Single prompts reach 21-25 tok/s.
- The LRU-explanation prompt stays at 13-18 because acceptance is low.
- Run-to-run spread is about ±1.5 tok/s.
- Drafter at 4 GB: acceptance 0.4-0.75, ~3-4 drafts and ~2.6 tokens per round.

## 10. GSM8K-30 task gate (1,500-token cap, `runs/gate_20t.sh`, `runs/gate-20t/`)

Drafter on (`oq4e-mtp`), greedy, effort none, scratch server. Base = 2750 MB, 8-row tile, τ 0.08, with today's lossless changes.

| setting | correct | capped | mean tokens |
|---|---|---|---|
| A: prelude/coda taus + 1-row tile, auto budget | **29/30** | 0 | 297 |
| B: 1-row tile, auto budget | 28/30 | 1 | 299 |
| base | 28/30 | 1 | 311 |

The settings differ only on gsm8k/87: B and base hit the cap there, while A finished in 1,473 tokens. A passes the task gate.

**User's choice (2026-11-27): A + auto budget**, accepted over the ppl rule (A is +2.1-2.7% ppl vs exact; KLD 0.020-0.024).

## Where it stopped, second pause (2026-11-27 afternoon, user: "pause for now, wrap it up safely")

**State:**
- The fork is at `a390dba`, tree clean.
- Nothing of ours is running: scratch servers stopped, no model loaded.
- **The service is NOT reinstalled.** It still runs `eeb9625` at 2750 MB. The user chose A + auto, but the reinstall itself still needs their OK.

**To install A + auto, after the user's go-ahead:**
- Rebuild the server: `go build -o ollama .`
- Install: `BUDGET_MB=auto VISITS=v0-5=0.16+v42-47=0.12 TILE=1 zsh install/install.sh`. It keeps KV tiered, ctx 32768 and the web setting, and backs up the old build first (cp -R ~/.local/ollama-inkling ~/.local/ollama-inkling-eeb9625.bak).
- Then a sanity chat and `python3 -I runs/chat_bench.py --port 11435 --label service-a-auto`.
- The studio launcher reads the budget as the first number of the settings value; with auto it is the MB a load would pick now.

## Where it stopped (2026-11-27, user: "wrap it up and pause safely")

**State:**
- The fork is at `cdb08a1` on `inkling-ssd`, tree clean.
- Nothing of ours is running.
- The service is still `eeb9625`: none of today's work is installed, and a reinstall needs the user's OK.

**Resume, in order:**
1. **Rerun the tau sweep on the new path** (about 3 min per policy):
   `runs/inkling-kld -text runs/eval_text.txt -budget-mb 2000 -chunk-scratch-mb 128 -margin-gb 2.0 -ref runs/kld-oq4e/ref.bin -out runs/kld-20t-tau2 -policies "weight:0.08+v0-5=0.16,weight:0.08+v0-5=0.24,weight:0.08+v0-5=0.16+v42-47=0.12,weight:0.08+v0-5=0.24+v42-47=0.16,weight:0.08+v0-5=0.16+v42-47=0.04,weight:0.1+v0-5=0.2"`.
2. **Sweep prefetch depth and N now that on-demand reads are faster:** `-prefetch router:4:1,router:4:2,router:6:1,router:8:1`.
3. **Measure the drafter's verify cost:** policy `weight:0.08+block3+draft0.15+rough0.2`, plus the split profile (`OLLAMA_INKLING_PROFILE=split`).
4. **First real-chat number on a scratch server:**
   - start it with `runs/guarded_serve.sh 11502 2000 threshold runs/serve-20t.log`;
   - run `python3 -I runs/chat_bench.py --port 11502 --label cdb08a1`;
   - repeat the bench at 2,750 MB, and once with Chrome closed at a bigger budget.
5. **Next levers:**
   - draft rows that cost less GPU (shared experts);
   - 4-bit attention projections or head (lossy, KLD-gate them);
   - a budget that follows free RAM.
   Not worth building: a new slot split (`runs/slot_alloc.py`: within 1%) and a v0 embedding prefetch (≤ ~1 ms).

## 11. Service reinstalled with A + auto (2026-11-27, user: "Yes, reinstall")

- **Installed:** `031c5fa` via `BUDGET_MB=auto VISITS=v0-5=0.16+v42-47=0.12 TILE=1 zsh install/install.sh`. The installer kept ctx 32768 and tiered KV.
- **Backup:** `~/.local/ollama-inkling-eeb9625.bak`, which includes the old plist.
- **Live settings** (`/api/inkling/settings`): auto budget, the taus, tile 1, OVERLAP on, chunked reads with 8 readers, ATTN_SHORT on, DRAFT_TAU 0.15.
- **Sanity chat:** correct answer, 17.7 tok/s cold. The runner loaded with `budget_mb=3564`; Chrome was closed and other apps were open.
- **Chat bench on 11435** (`runs/chat_bench.py`, drafter on): **16.9 tok/s at effort none (median 16.5), 19.6 at effort high (median 20.2)**, single prompts 15-21. That compares with 10.7 / 11.2 on 11-23.
- **To roll back:** `launchctl bootout gui/$UID/com.locallama.ollama-inkling`, copy the backup's `bin` and `lib` back to `~/.local/ollama-inkling` and its plist to `~/Library/LaunchAgents`, then `launchctl bootstrap gui/$UID ~/Library/LaunchAgents/com.locallama.ollama-inkling.plist`.

## 12. Round 2 (2026-11-27 evening): 20 tok/s at the Chrome-open floor

**User's rules for round 2:**
- Target: 20 tok/s with Chrome open (budget at the auto floor). Measure the 2,000 and 2,750 MB floors.
- Quality bar of setting A: GSM8K-30 ≥ 28/30.
- No requantizing.

**Bench:** `runs/bench_cfg.sh` runs a service-like scratch server per setting: taus, tile 1, Pi LoRA loaded, ctx 32768, tiered KV.
- Then `runs/chat_bench.py`: 8 prompts, greedy, 400 tokens, effort none and high, drafter on.
- The rate is the server's `eval_count / eval_duration`. "pooled" = tokens / decode time; ± is the stdev over runs.
- `results: runs/chat-bench-r2.jsonl`.

| setting | effort none | effort high | acceptance | tokens/round |
|---|---|---|---|---|
| base 2000 | 13.9 | 13.9 | 0.49 | 2.48 |
| base 2000 (repeat) | 14.5 | 14.1 | 0.50 | 2.47 |
| base 2000, Pi adapter on | 13.5 | — | 0.45 | 2.57 |
| DRAFT_TAU 0.3 | 11.9 | 11.9 | 0.30 | 1.77 |
| DRAFT_TAU 0.1 | 12.2 | 12.4 | 0.53 | 2.22 |
| lenient 0.5 | 13.4 | 13.8 | 0.51 | 2.40 |
| **lenient 0.25** | 15.0 | 16.1 | 0.59 | 2.83 |
| **lenient 0.1** | 16.0 | 15.7 | 0.58 | 3.26 |
| 2750, lenient 0.25 | 17.2 | 17.8 | 0.56 | 3.04 |
| 2750, lenient 0.1 | 19.3 | 19.2 | 0.61 | 3.46 |
| **3070 + MLX cache 256 + pool 64 + QMV + lenient 0.1** (same footprint as 2750) | **19.6** (mean 20.0) | **19.9** (mean 20.1) | 0.60 | 3.39 |

- **The base at 2,000 MB is ~14 tok/s, not 15-16.** The earlier number used ctx 8192, bf16 KV, no LoRA and 4 prompts.
- **DRAFT_TAU:** 0.15 stays best. Draft rows need their experts; starving them collapses acceptance.
- **Lenient acceptance** (`OLLAMA_SPEC_LENIENT=delta`, `20a3a87`, off by default): a draft token is also accepted when the target's score after penalties and the think bias is within log(delta) of the row's best. Lossy; GSM8K-gated.
- **The last row ran with Chrome open.** The user opened it mid-run; pressure stayed normal and 670 MB went to swap.
  - Its RAM-gate dry run had read 5.5 GB reclaimable and refused, but the old bench script did not check the gate.
  - The script now gates every load (`FORCE=1` skips the gate, only with the user's OK).
  - A minute later the gate read 9.0 GB with Chrome open: the earlier reading likely came while the previous runner was still exiting.
- **Two invalid runs, discarded:** the first reshuffle and QMV runs measured a leftover server.
  - Cause: the launcher's PID was a wrapper, not the guarded server.
  - Fix: `serve_like_service.sh` now `exec`s, and `bench_cfg.sh` refuses when the port is taken.

**More round-2 results** (Chrome open unless noted; "stack" = MLX cache 256 + pool 64 + QMV on, with the freed MB added to the expert budget):

| setting | temp | effort none | effort high | Pi (none) | tokens/round |
|---|---|---|---|---|---|
| 3070 stack, lenient 0.1 (2750 footprint) | 0 | 19.6 | 19.9 | — | 3.39 |
| 3070 stack, lenient 0.1 | 0.8 | 18.6 | 18.7 | — | 3.05 |
| **2320 stack, lenient 0.1 (2000 footprint)** | 0 | **18.5** | **18.4** | **18.6** | 3.23 / 3.53 |

- **GSM8K-30** (1,500 cap, 3070 stack, lenient 0.1): **29/30**, above the bar (base 28/30). The lenient 0.25 run was stopped at 7/7 because 0.1 had already passed.
- **RAM:** with Chrome open, reclaimable read 7.3-9.0 GB depending on tabs, so auto picks about 2.3-3.8 GB with the smaller cache and pool.
- **Bench bugs fixed:** zsh `${adapter:+--adapter $adapter}` passed one word, so the first Pi run failed at argument parsing.

## Where round 2 stopped (2026-11-27 night, user: "wrap it up soon")

**State:**
- Fork at HEAD on `inkling-ssd`, tree clean. Nothing of ours is running.
- **The service is still `46016e4` without the round-2 settings.** It needs the user's OK to reinstall.
- The lenient 0.05 bench was stopped at 4/16 runs, and its partial rows are dropped.

**Proposed install** (bench winner, GSM8K 29/30):
`go build -o ollama . && LENIENT=0.1 MLXCACHE=256 PREFETCH_MB=64 QMV=on zsh install/install.sh`. It keeps BUDGET_MB=auto, VISITS, TILE=1, LORA=pi, ctx 32768 and tiered KV. Back up first: `cp -R ~/.local/ollama-inkling ~/.local/ollama-inkling-46016e4.bak` (with the plist).

**What it means for the service:**
- auto then subtracts the smaller cache and pool, so it hands those MB to expert slots.
- Expected with Chrome open: ~18.5 tok/s at the 2,000 MB floor; ~19.6-19.9 at a 2,750-equivalent budget, which a lightly loaded Chrome allows.

**Not done:**
- lenient 0.05 (and its GSM8K);
- an auto floor of 2,750 (the user said "measure both, decide later");
- a service bench after a reinstall.

## 13. Service reinstalled with the round-2 stack (2026-11-27 night, user: "Yes, reinstall")

- **Installed:** `87dd2f0` via `LENIENT=0.1 MLXCACHE=256 PREFETCH_MB=64 QMV=on zsh install/install.sh`. It kept auto, VISITS, TILE=1, LORA=pi, ctx 32768 and tiered KV.
- **Backup:** `~/.local/ollama-inkling-46016e4.bak` (with the plist).
- **Live settings checked:** cache 256, pool 64, QMV on, tile 1, the taus; lenient 0.1 is in the plist.
- **Sanity chat:** correct, no errors.
- **Service bench** (4 prompts, greedy): 15.9 tok/s (none), 16.3 (high); acceptance 0.58, 3.9 tokens/round.
  - Chrome was open and memory pressure was at WARNING, so auto loaded at its **2000 MB floor**. The freed 320 MB did not reach the slots (the scratch 2320 MB runs gave 18.5), and the pressure itself costs speed.
- **Open decision (the user's):** raise the auto floor to 2320 (the old 2000 floor's footprint, since cache and pool shrank by 320 MB) or 2750: `BUDGET_MB=auto:2320-5000 zsh install/install.sh`.
- **Floor raised (user's choice):** reinstalled with `BUDGET_MB=auto:2320-5000`. The first load picked 2743 MB. Sanity chat correct, 16.1 tok/s on a short reply.
- **The user's `inkling` shortcut** (`~/.zshrc`, backup `~/.zshrc.bak-inkling`): `ollama run --verbose inkling2-mini:oq4e-mtp` on 127.0.0.1:11435, so timings show after every reply.
