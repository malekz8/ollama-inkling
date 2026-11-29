# Round 3: faster verify forwards at the 2,320 MB floor (2026-11-28, branch `inkling-speed-push`)

Worktree `ollama-inkling-fast` (build/ symlinked to the main checkout). The service and the main checkout are untouched.

## Profile first (`runs/fast-p0/split`, 2,320 MB, eval_text 1.5K tokens, service-like env, split profile)

Per forward (stages synced, so use the shares):

| | plain (1 row) | verify, 3 drafts (4 rows) | verify, 7 drafts (8 rows) |
|---|---|---|---|
| total | 138 ms | 223 ms | 335 ms |
| SSD read wait | 35 | ~80 | ~135 |
| MoE | 23 | 35 | 55 |
| attention | 28 | 32 | 37 |
| "host" | 4 | ~18 | ~46 |
| dropped routes (still computed) | 11% | 24% | 27% |
| prefetch recall | 0.48 | 0.25 | 0.16 |

- **Verify forwards are where the time goes.** At 3.3-3.5 tokens per round, a round is ~13 ms drafter + ~170-230 ms verify.
- **Read wait dominates verify.** The SSD is busy ~85 ms of a 223 ms forward. It is idle the rest, so better prediction can hide reads.
  - Router look-ahead ranks the **mean over rows** and queues N 4 per visit in all. In a verify forward the misses are the union of 4-8 rows, and draft rows only read at weight >= 0.15. Recall falls to 0.25 / 0.16.
- **"Host" is not Go CPU.** A CPU profile (`-cpuprofile`) shows ~36 ms CPU per verify forward, nearly all in `mlx_eval`.
  - The host timer includes `segmented`'s per-segment evals: visits whose experts do not fit the evictable slots run in synced segments.
  - The prelude and coda layers have only 11 slots at 2,320 MB, so 8-row verifies likely segment there. Now counted (`segmented visits / segments per forward` in the profile line).
- **Dropped routes still run.** The threshold policy's dropped routes (weight 0) run on slot 0 (or an anchor expert) and read a full expert each through GatherQMM.

## Plan claims that did not hold

- **The NVFP4 QMV kernel never runs on the base M5.** `GatherNVFP4QMV` is gated to M5 Pro/Max/Ultra (`applegpu_g17s`/`g17d`). This Mac is `Apple M5` / `applegpu_g17g`.
  - So `NVFP4_QMV=on` in the service is a no-op, and round 2's "QMV ~1%" was noise. There is no "3 vs 4 draft QMV cliff" here.
- **It is not bitwise on the base M5 anyway.** At widths >= 256 about half the outputs differ by 1 ulp from MLX's own GatherQMM on g17g (`MLX_NVFP4_QMV_ANY=1` runs the tests on any device).
  - The old tests pass only because their inputs are quarter-integers whose sums are exact in any order.
  - The 64-route / 8-route-tile / skip-ID kernel extension is built and bitwise against GatherQMM where the old kernel is (width < 256). It stays gated off on this chip.
- **Kernel count / sampler / sync overhead are small.** Round 1 measured this; the CPU profile agrees.
- **Requantizing `d.Folded` or a 4-bit `lm_head` screen** is out: no requantization (user rule).

## Built

1. `OLLAMA_INKLING_SKIP_DROPPED` (default on): decode visits run only their kept routes; dropped routes add zeros. This applies to the fits, overlapped and segmented paths, ungrouped only.
2. `OLLAMA_INKLING_PREFETCH=tau[:N[:depth]]` (opt-in): router look-ahead per row, weights normalized like the router (`sigmoid / sum of the top-k sigmoids`). Only misses that would pass the row's fetch threshold are queued: the visit tau for row 0, max(visit tau, draft tau) for draft rows. At most N per row.
3. `inkling-kld -cpuprofile`, and segmented-visit counters.

## Results

**SKIP_DROPPED** (`runs/fast-p0/skip1500-{off,on}`, 1,500 MB because the RAM gate refused 2,000 at the time):
- **Bit-identical:** KLD mean, p95, max and top-1 are equal to all printed digits for plain, block3 and block7.
- **Speed:**

| | off | on |
|---|---|---|
| plain, ms/token | 113.6 | 113.2 |
| block3, ms/verify | 199.0 | 200.6 |
| block7, ms/verify | 310.0 | **291.8 (-6%)** |

- It helps only big verifies: small gathers on slot 0 were cheap (likely cache hits). Kept on.

**Prefetch tau** (`runs/fast-p0/tau2320`, 2,320 MB, skip-dropped on): KLD is identical in all arms (prefetch is lossless).

| ms | router:4 | tau:4 | tau:8 |
|---|---|---|---|
| plain, ms/token | 101.8 | 98.9 | 98.5 |
| block3, ms/verify | 167.4 | 165.6 | 173.2 |
| block7, ms/verify | 238.9 | 235.2 | 225.9 |
| recall plain / block3 / block7 | 0.48 / 0.25 / 0.16 | 0.66 / 0.70 / 0.72 | 0.69 / 0.71 / 0.72 |

- Read wait falls 10-20%, but the totals move only 1-5%. More wasted reads (9.5 -> 23 per token in plain) compete for the SSD, and the GPU wait at syncs rises a little.
- **Segmented visits:** 5.8 per block3 forward and 11.1 per block7 forward, out of 12 prelude/coda visits, at ~2 segments each.
  - So nearly every 8-row verify splits its 11-slot edge layers, each piece a sync with serialized reads.
  - Next test: `OLLAMA_INKLING_EDGE_SLOTS` (scales the edge layers' slot share at the same budget). This one is not lossless: residency changes the drop decisions.

**EDGE_SLOTS** (`runs/fast-p0/edge{2,3}`, tau:4, 2,320 MB): rejected.

| | 1 (11/32 slots) | 2 (17/26) | 3 (22/21) |
|---|---|---|---|
| block7, ms/verify | 235 | 221 | 213 |
| block7, kept/forward | 6.41 | 5.70 | 5.41 |
| block7, **ms/kept token** | **36.7** | 38.8 | 39.5 |
| block3, ms/kept token | 47.1 | 47.1 | 47.1 |
| plain, ppl vs exact | -0.09% | +0.77% | +1.34% |

- Fewer splits, but the core layers lose slots. Draft rows then drop more and go rough (12% -> 15-21%), so fewer drafts are kept.
- Default stays 1. The knob remains for experiments.

## Real chat (`runs/bench_cfg.sh`, service-like: ctx 32768, tiered KV, visit taus, tile 1, LoRA pi, cache 256, pool 64, lenient 0.1; greedy, 8 prompts x effort none/high)

| budget | A: SKIP_DROPPED=off, PREFETCH=router | B: skip on, PREFETCH=tau | paired |
|---|---|---|---|
| 2,320 MB | 19.17 / 19.34 tok/s | **20.49 / 21.25** | +9.3% mean, +6.5% median, 13/16 faster |

- Drafter: A had 3.65 drafts and 3.27 tokens per round (acceptance 0.62); B 4.44 and 3.55 (0.57). Cheaper verifies let the depth controller draft deeper.
- Both changes are lossless (KLD identical on real weights), so no GSM8K run is needed for them.
- A is above round 2's 18.5 because more RAM was free (pressure normal, no Chrome).
- **4,000 MB, partial:** A finished at 21.87 / 21.99 tok/s. B was stopped after 3 of 16 runs (22.01 on effort none over those 3); the user paused. Not a result yet.

## Final check and defaults (2026-11-28 evening)

- **tau is now the default prefetch.** `OLLAMA_INKLING_PREFETCH=router` restores the old look-ahead.
- **SKIP_DROPPED is on by default.** EDGE_SLOTS stays 1.
- **Real-weight check, final build** (`runs/fast-p0/final-{old,new}`, 2,320 MB, service env). Old = SKIP_DROPPED off + router:4; new = defaults.
  - KLD mean, NLL delta, ppl vs exact and top-1 are identical to every digit: plain 0.015340035949915011 / -0.092%; block3 0.042848355261747136 / +3.633%.
  - Plain is 99.1 vs 99.4 ms/token (noise). Block3 is 178.4 -> **163.6 ms/verify**.
- **Tests:** `go test ./mlx/ ./mlxrunner/ ./mlxrunner/cache/ ./mlxrunner/model/inkling2/ ./mlxrunner/sample/ ./cmd/inkling-kld/` pass (inkling2 twice). The settings-report test now expects tau.
  - `MLX_NVFP4_QMV_ANY=1` makes `TestGatherNVFP4QMVWide` fail on the base M5 by design: it is the qualification check that shows the kernel is not bitwise there.

**Open:**
- the 4,000 MB chat bench of the new defaults (A: 21.87 / 21.99 tok/s);
- a service reinstall (ask first; drop QMV=on, which does nothing on the base M5);
- the split prelude/coda visits;
- quantized-KV attention for long contexts.

## Service reinstalled at `363f4a3` (2026-11-28 night, user: "Yes, reinstall")

- **Backup:** `~/.local/ollama-inkling-955309f.bak` (with the plist).
- **Settings:** kept: auto:2320-13760, ctx 32768, tiered KV, visit taus, tile 1, lenient 0.1, cache 256, pool 64, LoRA pi.
  - Removed `OLLAMA_INKLING_NVFP4_QMV` (`QMV= zsh install/install.sh`): it does nothing on the base M5.
  - New defaults are live: the log shows `prefetch=tau:4:1`; SKIP_DROPPED is on by default.
- **The first sanity chat stalled ~10 min:** the lid was closed (pmset: Clamshell Sleep 17:59:03 -> 18:08:59), not a bug. On rerun: correct (12:10), 21.9 tok/s.
- **Service bench** (auto picked 4,062 MB, pressure normal): **21.30 / 22.84 tok/s** (effort none / high), 3.94 drafts and 3.34 tokens per round.
  - The old build at 4,000 MB on the scratch server gave 21.87 / 21.99. At ~4 GB the gain is within noise (+/- ~1). The clear gain is at the 2,320 floor (+9%), where reads dominate.
