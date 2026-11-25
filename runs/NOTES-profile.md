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

## Read side (2026-11-24 evening)

- **8 readers instead of 4:** 178 ms/token vs 163 (read wait 84 vs 79; the run also wrote a route trace). No
  gain, so the default stays 4.
- **Eviction ceiling:** `trace_tools.py simulate --refill opt` (Belady, perfect future knowledge) at 9 slots per
  layer reaches hit rate 0.546 vs LRU 0.496, i.e. only 10% fewer fetches. Eviction policy is not worth building.
- **Slots are the lever:** 9 -> 13 -> 18 slots per layer: 193 -> 160 -> 128 fetches/token (old oQ2.5e trace).
- **Next lossless lever (not built):** the 8-bit token embedding table (~460 MB of the 1.82 GB resident
  non-expert weights) is read one row per token. Reading rows from the blob (as the expert banks are) frees that
  RAM for ~100 more slots at the same footprint, bit-identical.
- **Loop-pass reuse:** 59% of a core layer's experts in pass p+1 were chosen in pass p for the same token (64% of
  the mass). LRU with ~9 slots per layer already keeps most of them.

## Per-visit taus (`6b95d84`)

- `runs/trace-oq4e-1g.bin`: oQ4e route trace at 1000 MB, threshold 0.08, eval_text.
- `runs/visit-tau-table.json` (`visit_tau_calib.py table`): reads and dropped mass per visit and tau. It sums to
  129.1 reads/token at 0.08, the real run's number. Core visits fall from ~2.3 to ~0.3 reads going 0.08 -> 0.16;
  prelude and coda visits only from ~3.3 to ~1.4.
- **Not done:** the group sensitivity runs (`runs/visit_tau_sens.sh 1000 0.16 0.08`, 5 policies, ~25 min) were
  stopped before the first finished. Then write `runs/visit-tau-sens.json`
  (`{"base_tau": 0.08, "base_kld": 0.01717, "groups": [{"visits": [a, b], "kld_per_mass": s}, ...]}`, where
  s = (KLD_group - 0.01717) / (dropped mass at 0.16 - at 0.08 for the group's visits, from the table)), run
  `visit_tau_calib.py solve`, and validate the printed policy with one inkling-kld run.

## Per-visit taus: results (2026-11-24 late)

Group sensitivity at 1 GB (raise one group to 0.16, rest 0.08; base KLD 0.0172, 129.1 fetches/token):
prelude +0.0053 KLD / -11.9 fetches, core pass 0 +0.0115 / -25.3, pass 1 +0.0112 / -20.1, pass 2 +0.0160 / -23.6,
coda +0.0193 / -11.7. **The additive model failed:** the solver's policies were predicted at KLD 0.0100 / 0.0084
and measured 0.0188 / 0.0168. Visits share each layer's slots (fetching more churns them), and heavy dropped
experts cost far more than light ones; a w^2 refit still under-predicts. So candidates are tested directly.

| budget | policy | KLD | ppl | fetches/t | ms/t |
|---|---|---|---|---|---|
| 1 GB | weight:0.08 | 0.0172 | +1.34% | 129.1 | 163 |
| 1 GB | 0.08 + coda (42-47) exact | 0.0156 | +1.40% | 140.6 | 178 |
| 1 GB | 0.08 + v30-47=0.04 | 0.0119 | **+0.39%** | 151.3 | 181 |
| 2 GB | weight:0.08 | 0.0165 | +1.13% | 78.6 | 132 |
| 2 GB | **0.08 + v30-47=0.04** | 0.0138 | **+0.42%** | 94.0 | 147 |
| 2 GB | 0.12 + v30-47=0.04 | 0.0199 | +1.40% | 73.1 | 126 |
| 2 GB | 0.16 + v30-41=0.06 + v42-47=0.02 | 0.0313 | +3.15% | 62.2 | 120 |

- Today's default (uniform 0.08) is **outside the gate** at 1 and 2 GB (it was +0.88% at 2,750 MB).
- `weight:0.08+v30-47=0.04` is the only policy inside the gate (ppl <= +0.5%), at ~11% more ms/token than today.
- Raising the early visits costs more than the 1 GB sensitivity runs suggested; there is no free speed left in
  thresholds. The speed has to come from reads (more slots) and GPU time, not from dropping more.

## LoopCD accuracy gate (math only, 2026-11-24 night, `runs/loopcd-gate/`)

`runs/loopcd_gate.sh 2000 "<omega>"` with `GATE_ARGS="--n-code 0"`: 30 GSM8K test problems (a fixed spread),
greedy, reasoning_effort none, 640-token cap, scratch server at 2,000 MB, threshold 0.08. Chrome was open
(memory pressure warn); that affects tok/s only, not the answers.

| omega | correct | tokens/answer | capped (640) | tok/s |
|---|---|---|---|---|
| 0 (today) | 27/30 | 289 | 2 | 6.7 |
| 0.2 | 27/30 | 267 | 2 | 6.9 |
| 0.3 | 27/30 | 317 | 4 | 6.8 |

- Every per-problem difference between the settings is a capped answer (Inkling thinks even at effort none); the
  only wrong final answer is gsm8k/835 (omega 0 and 0.2). LoopCD shows **no measurable gain**; it passes the
  "within 1 point" gate trivially, but there is nothing to ship it for. Default stays omega 0. omega 0.3 makes
  answers longer (317 vs 289 tokens), which costs time.
- Code was dropped (user's call): with a 640-token cap, all 17 failed HumanEval answers were empty (still
  thinking at the cap), so the code numbers measured the cap, not the model.
- A stronger test would need a cap of ~1,500 tokens and more problems; one problem here is 3.3 points.

## Measurements before B1 / A1 (2026-11-25)

**ms/token against context** (`runs/kld-ctx-scaling`, long_text, 64 scored positions per island, 1 GB budget because
16K at 2 GB did not fit the RAM gate; the budget shifts the read wait, not the slope):

| context | exact, bf16 | 0.08, bf16 | 0.08, tiered |
|---|---|---|---|
| ~1K | 222 | 162 | 160 |
| ~4K | 197 | 130 | 133 |
| ~8K | 248 | 178 | 185 |
| ~16K | 250 | 193 | 214 |

Decode grows ~+50-80 ms/token from 4K to 16K (the base-M5 attention fallback: fp32 history cast, dense mask,
per-query SDPA loop). Tiered adds +7 ms at 8K and +21 ms (+11%) at 16K. Tiered vs bf16 KLD vs exact on this text:
0.0070 vs 0.0071. Single points are noisy (~±15 ms) because the reads depend on the text.

**Drafter** (`OLLAMA_INKLING_PROFILE=draft`, oq4e-mtp, 1.5 GB): 12.8-13.4 ms per proposal (7 rows), flush ~1 ms;
~2.4 tokens per round and ~300 ms per round in all, so the drafter is ~4% of decode. Vocabulary trimming (FR-Spec)
can save at most ~4%: low priority.

**Loop attribution, thinking penalty** (`runs/loop-attrib`, 6 synthetic weight-space tasks with checkers, think on,
seed 1, cap 6,000 tokens, 2 GB, oq4e without drafter, tiered KV):

| penalty | pass | thinking+answer tokens | capped | mean repetition | tok/s |
|---|---|---|---|---|---|
| -2 (default) | 6/6 | 8,360 (362-2,231 per task) | 0 | 0.005 | ~7.5 |
| -1 | 6/6 | 7,994 (284-2,447) | 0 | 0.003 | ~7.5 |

No loops in either arm: these tasks are too easy to reproduce 8-17K-token loops, so the penalty is not ruled in or
out for hard tasks. Harder synthetic tasks are needed (e.g. 4-bit parity with 3 layers, a sorting network as
weights). Per-task differences (max: 1,944 vs 1,097 tokens) are within one-sample noise.

## B1(a): fused relative attention on the base M5 (`13261e4`)

MLX on the base M5 (applegpu_g17g) runs split (2-pass) vector SDPA in 32 blocks for grouped heads with >= 4,096
visible keys and a one-pass kernel below. The fused path now matches that case, so global visits past 4K keys skip
the fallback (FP32 history copy, dense bias, one SDPA per verify row). Same run as the context table above,
reusing its reference (`runs/kld-ctx-scaling-b1`):

| context | bf16 before -> after | tiered before -> after |
|---|---|---|
| ~1K | 162 -> 167 (path not active) | 160 -> 159 |
| ~4K | 130 -> 136 (path not active) | 133 -> 131 |
| ~8K | 178 -> 168 | 185 -> 172 |
| ~16K | 193 -> 176 | 214 -> 187 |

- **Bit-identical on real weights:** KLD, top-1 and NLL are equal to the last digit before and after, for bf16 and tiered.
- Tiered overall 173 -> 162 ms/token; GPU wait at syncs 89.5 -> 80.0 ms. Microbenchmark at ~6K keys: 8 verify rows
  2.75 -> 1.50 ms per call, single query unchanged.
- Not covered yet: local visits (window 1,024: MLX uses its one-pass kernel there, still behind the FP32 copy) and
  global visits under 4K keys. Matching those is near-exact, not bit-identical; a KLD-gated follow-up.
- Not in the installed service until a reinstall (ask the user).
