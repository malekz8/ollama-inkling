# Decode profile, direct slots and LoopCD on oQ4e (2026-11-24)

All runs: `runs/inkling-kld -model inkling2-mini:oq4e -text runs/eval_text.txt -budget-mb 1000 -chunk-scratch-mb 256
-margin-gb 2.0 -policies weight:0.08 -ref runs/kld-oq4e/ref.bin` (1,528 teacher-forced positions, 223 slots, router
prefetch N 4). 1 GB is about what the RAM gate allows with the desktop apps open. KLD and ppl are against the 3-pass
exact reference.

## Where a token goes (before direct slots, `runs/kld-profile`)

| part | ms/token |
|---|---|
| SSD read wait (129 fetches/token, hit rate 0.51) | 79.9 |
| GPU wait at the 48 routing syncs (~1.6 ms per visit, flat across visits) | 76.1 |
| installs (FromBytes copy + slice update) | 14.4 |
| rest (graph build, coda tail after the last sync, output head) | 14.2 |
| host work between syncs | 2.2 |
| **total** | **186.9** |

- The CPU barely idles (host 2.2 ms), so the "missing time" is GPU work, ~1.6 ms per visit: several times what the
  visit's weights take to stream at memory bandwidth. Next: split a visit (attention, loop gates, MoE, head).
- Reads are SSD-bound at this budget: 129 x ~4.5 MB = ~580 MB/token in ~80 ms (~7 GB/s, the measured ceiling with
  parallel readers, INKLING.md). Prefetch can only hide them behind compute; fewer bytes need reuse or budget.
- At 1 GB, threshold 0.08 is ppl +1.34% / KLD 0.017: over the quality gate (it passes at 2,750 MB).

## Direct slot writes (`07e6daf`, on by default)

| | ms/token | GPU at syncs | installs | ppl |
|---|---|---|---|---|
| before | 186.9 | 76.1 | 14.4 | +1.34% |
| direct slots | 163 | 67.3 | 0.0 | +1.34% (identical KLD) |

-13% per token, same numbers. Run-to-run noise was ~±2 ms (four identical runs: 187-189).

## LoopCD sweep (`runs/kld-loopcd/`)

| passes | omega | mean KLD | top-1 | ppl vs exact | ms/token |
|---|---|---|---|---|---|
| 3 | 0 | 0.0172 | 0.957 | +1.34% | 163 |
| 3 | 0.2 | 0.0201 | 0.955 | +1.92% | 169 |
| 3 | 0.3 | 0.0234 | 0.954 | +2.41% | 177 |
| 2 | 0.2 | 0.726 | 0.762 | +104% | 127 |

- **2 passes is broken** (ppl doubles). Inkling is `is_varloop: false`, trained at 3 passes only; the paper's models
  were trained with variable depth. The remaining 2-pass runs were cut at the user's request.
- At 3 passes LoopCD moves the distribution away from exact on purpose, so perplexity against exact cannot say if it
  helps; only the task-accuracy gate can. It costs nothing in reads (fetches/token unchanged); the ms/token spread is
  within noise plus a few elementwise ops.

## GPU split per visit (`OLLAMA_INKLING_PROFILE=split`, `runs/kld-split`)

Same run as above, with a GPU sync after every stage (about 5 extra per visit). Split total 203 ms/token vs 163
unsplit, so each extra sync costs ~0.17 ms. The 48 routing syncs of a normal step therefore cost ~8 ms/token
in fixed overhead.

| stage (per token, 48 visits) | ms | per visit | minus ~0.17 ms sync |
|---|---|---|---|
| pre-attention (residual mix, loop gates, 3 norms) | 12.9 | 0.27 | ~0.10 |
| attention + output conv (8-bit projections, ~19 MB/visit) | 29.9 | 0.62 | ~0.45 |
| FFN input (mix + gate) | 10.6 | 0.22 | ~0.05 |
| router (routing sync) | 12.9 | 0.27 | ~0.10 |
| MoE combine + FFN conv + add (8 x ~4.5 MB NVFP4) | 37.6 | 0.78 | ~0.6 |
| output mix/norm | 0.2 | | |
| head + tool scoring + graph build | 17.2 | | |

- No single hotspot: attention and the MoE each run ~2-3x their weight-streaming time (19 MB in ~0.45 ms, 36 MB in
  ~0.6 ms vs ~0.16 and ~0.3 ms at ~120 GB/s). This is what batch-1 decode with many small kernels looks like.
- Levers: fewer kernels per visit (compile/fuse the elementwise chains of the mixes, gates and epilogues), fewer
  syncs (~0.17 ms each), and the head (8-bit, ~463 MB per token, ~4 ms at bandwidth).
