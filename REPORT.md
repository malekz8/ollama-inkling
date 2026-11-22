# Inkling-2-Mini on a 16 GB Mac: fork report (2026-11-21)

Fork of Ollama v0.40.17 in `locallama/ollama-inkling`, branch `inkling-ssd` (14 commits, `6ed5c90`..`6e1efd2`).
Model: `mlx-community/Inkling-2-Mini-oQ2.5e-mtp` (11.5 GB on disk; 26.4B total, 3.4B active; 128 experts x
24 layers, top-8; layers 6-17 run 3 times per token). Imported as `inkling2-mini:oq25e` (default mode) and
`inkling2-mini:oq25e-exact`. Measurements: `runs/NOTES-sweeps.md`. Design details: `INKLING.md`,
`PREFETCH-DESIGN.md`.

## Features

| # | Feature | Status | Key result (real weights unless noted) |
|---|---|---|---|
| 1 | oQ checkpoint loader (affine 2/3/8-bit experts and linears, fused projections split, vision skipped) | done | bit-identical to the publisher layout on a tiny model; loads in ~1 s |
| 2 | SSD expert cache: fixed RAM budget of expert slots, the rest read from the model files (pread, no file-cache copy) | done | runs with 7-30% of experts in RAM |
| 3 | Expert modes: `exact` (fetch every miss), `fast` (never fetch), `threshold` (fetch a miss only if its routing weight >= tau) | done | threshold weight 0.08 is the default: 37% fewer SSD reads than exact, mean KLD 0.006, same answers. fast breaks the model at feasible budgets |
| 4 | Routing trace + offline analysis/simulator (`runs/trace_tools.py`) | done | flat weights, strong reuse across tokens, layer-to-layer predictability; adaptive LRU beats static plans 2-3x |
| 5 | Teacher-forced KLD tool `cmd/inkling-kld` (RAM gate, watchdog, policies, prefetch, KV, chat transcripts, long context) | done | used for every number in this report |
| 6 | Next-visit prefetch (router look-ahead, co-occurrence, both) into a staging pool | done | default router, 8/visit: 139 -> 120 ms/token at 1.5 GB, bit-identical |
| 7 | MLX buffer-cache cap (512 MB) | done | fixed a slow climb to critical memory pressure |
| 8 | Per-visit memory scopes in the forward | done | fixed long-prefill blow-up (+1.16 GB per visit before) |
| 9 | Position-aware prefill chunks in the runner (Inkling caps them without fused attention kernels) | done | 8.8K-token prompt via `ollama serve`: 94 tok/s prefill, normal pressure |
| 10 | Tiered KV, phase 1: global-layer KV by age, bf16 -> q8 -> q4 -> floor | done, off by default | 8K: floor 4 +0.04-0.15% perplexity, KV 268 -> 89 MB |
| 11 | Tiered KV, phase 2: system and user tokens pinned at bf16 | done, off by default | tiny model: KLD 0.0005 pinned vs 0.0009 unpinned; real-weights check not finished |
| 12 | Tolerant watchdogs (stop only after 5 s of critical pressure), guarded test launcher | done | |

Typical speed today (1.2-2 GB expert budget, limited by free RAM with apps open): decode 7.6-8.6 tok/s,
prefill ~94 tok/s. Bigger budgets cut SSD reads sharply (simulated: 2.5 GB -> 67 fetches/token, 5.5 GB -> 25).

## How to test

All commands from `~/Desktop/Claude Code Projects/locallama/ollama-inkling`.

**Unit tests (no real model, safe any time, ~2 min)**
```
GOFLAGS=-mod=mod GOPROXY=off GOTOOLCHAIN=local go test ./mlx/ ./mlxrunner/ ./mlxrunner/cache/ ./mlxrunner/model/inkling2/ ./cmd/inkling-kld/ ./create/... ./model/renderers/
```

**Chat with the model (real load: check free RAM first; needs ~ 2.5 GB + budget + 2.5 GB margin)**
```
zsh runs/guarded_serve.sh 11502 1500 threshold runs/serve.log     # port, expert budget MB, mode, log
OLLAMA_HOST=127.0.0.1:11502 ./ollama run inkling2-mini:oq25e      # in another terminal
```
The launcher stops only its own server after 5 s of critical memory pressure. Stop it with Ctrl-C.
Options are environment variables set before the launcher, for example:
- `OLLAMA_INKLING_EXPERT_MODE=exact|threshold|fast`, `OLLAMA_INKLING_THRESHOLD=0.08`, `OLLAMA_INKLING_THRESHOLD_RULE=weight|mass|rank`
- `OLLAMA_INKLING_PREFETCH=off|router|cooc|both`, `OLLAMA_INKLING_PREFETCH_N=8`
- `OLLAMA_INKLING_KV=tiered`, `OLLAMA_INKLING_KV_FLOOR=4`, `OLLAMA_INKLING_KV_PIN=system,user`
- `OLLAMA_INKLING_MEMLOG=1` (per-visit memory log), `OLLAMA_DEBUG=1` (cache hit-rate stats)

**Measure quality vs exact (KLD tool; has its own RAM gate)**
```
runs/inkling-kld -text runs/eval_text.txt -budget-mb 1500 -out runs/kld-eval -ref runs/kld-eval/ref.bin \
  -policies threshold:weight:0.08,exact -prefetch off,router
```
Add `-dry-run` to see the gate and plan without loading. Long context / tiered KV:
```
runs/inkling-kld -text runs/long_text.txt -ctx 8192 -max-tokens 8192 -kv tiered -kv-q8 1024 -kv-q4 3072 \
  -kv-floor 4 -score-last 256 -score-at 2048,5120 -buckets 1024,3072 -budget-mb 1200 -out runs/kld-kv8k
```

**Routing patterns (offline, no model)**
```
python3 -I runs/trace_tools.py all runs/trace-eval.bin runs/trace-calib.bin
python3 -I runs/trace_tools.py simulate runs/trace-eval.bin --calib runs/trace-calib.bin --budget-mb 1500,4000
```

## Next steps

1. **Finish the tiered-KV checks**: pinned vs unpinned on `runs/chat_eval.jsonl` (~12 min, reference saved):
   ```
   runs/inkling-kld -model inkling2-mini:oq25e -chat runs/chat_eval.jsonl -score-role assistant -kv tiered \
     -kv-pin none,system+user -kv-recent 256 -kv-q8 512 -kv-q4 1024 -kv-floor 4 -budget-mb 1200 -out runs/kld-chat-pin
   ```
   then the 32K needle test (`python3 -I runs/needle.py --floors 4,3 --budget-mb 1500`; needs ~9 GB free).
   If both pass, turn tiered KV on by default with floor 4.
2. **Bigger expert budget**: measure 3-5 GB budgets with apps closed (the largest remaining speed lever).
3. **Thinking-only penalties** (hesitation tokens inside thinking blocks) and **MTP drafting**
   (`mtp.safetensors` is not imported yet; the drafter must be added to the manifest first).
4. **Long-prefill speed**: prefill re-reads non-resident experts every chunk; a layer-major prefill or keeping
   prefill-hot experts longer would cut that.
5. **Install** the fork as the Ollama on port 11434 (LaunchAgent, stock Ollama's server and auto-update off;
   with an uninstall script). Persistent change: ask first.
6. **qwenara studio** entry (`serve-inkling-ollama.sh`, models.json entries for fast/exact).
7. Ideas parked: HOBBIT-style low-bit fallback experts for dropped routes (only for a subset: all experts at
   1-bit would be ~4.8 GB), speculative slot writes for prefetch, relevance-aware KV demotion (phase 3).

## Known limits
- On base M-series chips the fused relative-attention kernels are unavailable; long prompts use smaller prefill
  chunks and are slower.
- The RAM gate keeps a 2.5 GB margin; with usual apps open it allows only ~1.2-1.5 GB of experts.
- Tiered KV caches issue no snapshots, so cross-slot prefix reuse recomputes.
- `inkling2-mini:oq25e` is in the real Ollama store; stock Ollama 0.40.15 lists it but cannot run it.
