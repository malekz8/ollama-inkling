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
