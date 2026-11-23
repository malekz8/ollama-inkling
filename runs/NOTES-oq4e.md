# oQ4e on the 16 GB M5 (2026-11-22)

Model `inkling2-mini:oq4e` (mlx-community/Inkling-2-Mini-oQ4e-mtp rev 3eea042751; NVFP4 experts in layers 0-19,
affine 4-bit in 20-23). Text `runs/eval_text.txt` (4 documents, 1528 scored positions, ctx 2048), teacher-forced
with `runs/inkling-kld`. Budget 2000 MB = 446 expert slots (oQ2.5e at 2000 MB: ~700). Chrome closed; other apps
as usual.

## Quality and speed vs oQ2.5e

oQ2.5e reference: `runs/kld-eval` (same text, 2000 MB, exact, no prefetch): NLL 0.7909, 191 ms/token.

| run | NLL | ppl vs oQ2.5e exact | KLD vs oQ4e exact | top-1 | fetched/token | ms/token | MLX peak |
|---|---|---|---|---|---|---|---|
| oQ4e exact, no prefetch | 0.7499 | -4.0% | 0 | 1.000 | 117.8 | 198 | 3.95 GB |
| threshold 0.05, router 8 | 0.7611 | -2.9% | 0.0119 | 0.961 | 106.4 | 169 | 5.83 GB |
| threshold 0.08, router 8 | 0.7611 | -2.9% | 0.0165 | 0.961 | 78.6 | 147 | 5.80 GB |
| threshold 0.12, router 8 | 0.7784 | -1.2% | 0.0337 | 0.940 | 38.9 | 126 | 5.80 GB |

- oQ4e is 4% lower perplexity than oQ2.5e in exact mode, and at the default policy (0.08 + router 8) it is still
  2.9% better than oQ2.5e's exact mode.
- The speed cost of the bigger experts is small at this budget: exact 198 vs 191 ms/token. Reads per token are
  528 MB (exact) because each miss is ~4.5 MB.
- 0.08 keeps the dNLL of 0.05 (+1.1%) at 13% less time; 0.12 doubles the KLD for another 14%. 0.08 stays the default.
- KLD per threshold is about 2-3x oQ2.5e's at the same tau (oQ2.5e 0.08: 0.006), with the same answers at 0.08 in
  oQ2.5e's free-running checks; oQ4e's distributions are sharper, so the same dropped mass moves KL more.
- MLX peak was 5.8 GB in the prefetch runs vs 3.95 GB in the exact run without prefetch (the tool reports the
  process peak; the first prefetch run set it). Not yet split into staging pool vs other buffers.

## NVFP4 mode, prefetch N, budget

| run (threshold 0.08 unless noted) | budget | NLL / dNLL | ms/token | read MB/token | wasted reads/token | MLX peak |
|---|---|---|---|---|---|---|
| exact, NVFP4 act (publisher W4A4 path, default) | 2000 | 0.7499 | 198 | 528 | - | 3.95 GB |
| exact, NVFP4 weight (MLX weight-only, oMLX) | 2000 | 0.7538 | 203 | 528 | - | 3.95 GB |
| router N 4 | 2000 | +0.0112 | 147 | 390 | 8.5 | 3.95 GB |
| router N 8 | 2000 | +0.0112 | 147 | 593 | 53.8 | 5.80 GB |
| router N 12 | 2000 | +0.0112 | 154 | 841 | 109.3 | 5.82 GB |
| router N 4 | 2750 (613 slots) | +0.0087 | 135 | 306 | 7.2 | 4.70 GB |
| router N 8 | 2750 | +0.0087 | 131 | 479 | 46.0 | 7.32 GB |

- `act` stays the default: 0.4% lower perplexity than weight-only and a little faster.
- Prefetch N 4 for oQ4e: as fast as N 8 at 2000 MB and 3% slower at 2750 MB, with 35-50% fewer SSD reads and
  1.9-2.6 GB less MLX peak. The cache now picks N 4 when experts average over 4 MB and N 8 otherwise
  (`prefetchNFor`); `OLLAMA_INKLING_PREFETCH_N` still overrides.
- Service setting kept: 2750 MB budget, threshold 0.08, N 4 (auto): 135 ms/token (7.4 tok/s teacher-forced),
  +0.88% perplexity vs oQ4e exact, i.e. 3.2% below oQ2.5e exact. 3500 MB was refused by the RAM gate (9.16 GB
  reclaimable with Chrome closed, 9.40 needed) and is not measured.
