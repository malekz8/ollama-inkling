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
