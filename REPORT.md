# Inkling-2-Mini on a 16 GB Mac: fork report (2026-11-21)

Fork of Ollama v0.40.17, branch `inkling-ssd` (`6ed5c90`..HEAD).
Model: `mlx-community/Inkling-2-Mini-oQ2.5e-mtp` (11.5 GB on disk; 26.4B total, 3.4B active; 128 experts x
24 layers, top-8; layers 6-17 run 3 times per token). Imported as `inkling2-mini:oq25e` (default mode),
`inkling2-mini:oq25e-exact` and `inkling2-mini:oq25e-mtp` (with the bundled drafter). Measurements: `runs/NOTES-sweeps.md`. Design details: `INKLING.md`,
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
| 11 | Tiered KV, phase 2: system and user tokens pinned at bf16 | done, off by default | real 7.2K agent chat, floor 4: KLD 0.00214 unpinned vs 0.00191 pinned, KV 243 -> 89 MB |
| 12 | Tolerant watchdogs (stop only after 5 s of critical pressure), guarded test launcher | done | |
| 13 | Thinking-only penalties: 46 overthinking-marker tokens at -2, only inside `<\|content_thinking\|>` (generic sampler gate, speculation-aware) | done, on by default | markers/100 thinking words 2.31 -> 1.43 and 3.95 -> 2.37; code prompt finished in 425 tokens instead of hitting 1000; answers outside thinking byte-identical |
| 14 | MTP drafting: bundled DSpark drafter imported (`inkling2-mini:oq25e-mtp`) | done, optional tag | acceptance ~0.5; only +3% decode at 1.2 GB (each verify row pulls more experts off the SSD) |
| 15 | Installed beside stock Ollama: LaunchAgent on 127.0.0.1:11435 with a runner watchdog, uninstall script | done, installed | stock Ollama.app on 11434 untouched |
| 17 | oQ4e (NVFP4 experts in layers 0-19, affine 4-bit in 20-23) in the oQ loader and the SSD cache; `OLLAMA_INKLING_NVFP4=act\|weight` | done, tiny-model tests only | mixed NVFP4/affine tiny model bit-identical through the cache; imported as `inkling2-mini:oq4e`, `:oq4e-exact`, `:oq4e-mtp`; real-weight runs not done yet |
| 18 | Web tools: `/api/inkling/web_search` (DuckDuckGo, no key) and `/api/inkling/web_fetch` (public pages only); `/web on` in `ollama run`, studio shim, Pi extension | done, not in the installed service yet | live search and fetch on a scratch server; CLI loop and shim tested against fakes |
| 16 | qwenara studio entry (the author's local coding-agent UI, not in this repo) `inkling2-mini` (threshold / mtp / exact) through `serve-inkling-ollama.sh` + `inkling_shim.py` | done | studio-shaped streaming request: thinking, tool call, tool-result round all correct |

Typical speed today (1.2-2 GB expert budget, limited by free RAM with apps open): decode 7.6-8.6 tok/s,
prefill ~94 tok/s. Bigger budgets cut SSD reads sharply (simulated: 2.5 GB -> 67 fetches/token, 5.5 GB -> 25).

## How to test

All commands from the repository root. Build first: `go build -o ollama .` (after the stock CMake build of
`build/lib/ollama`, see docs/development.md); the model goes in `~/models/Inkling-2-Mini-oQ2.5e-mtp` (Hugging Face
`mlx-community/Inkling-2-Mini-oQ2.5e-mtp`).

**Unit tests (no real model, safe any time, ~2 min)**
```
GOFLAGS=-mod=mod GOPROXY=off GOTOOLCHAIN=local go test ./mlx/ ./mlxrunner/ ./mlxrunner/cache/ ./mlxrunner/model/inkling2/ ./cmd/inkling-kld/ ./create/... ./model/renderers/
```

**Use the installed service (127.0.0.1:11435; loads on the first request, unloads after 5 min idle)**
```
OLLAMA_HOST=127.0.0.1:11435 ~/.local/ollama-inkling/bin/ollama run inkling2-mini:oq25e       # or :oq25e-mtp, :oq25e-exact
```
It has a fixed 2.5 GB expert budget (since 2026-11-22; was 1.5) and no RAM gate of its own (its watchdog stops the model runner after 5 s of
critical pressure), so check free RAM (~6 GB needed) before a long session. Log: `~/Library/Logs/ollama-inkling.log`.
Settings: re-run `install/install.sh` with `BUDGET_MB=`, `CTX=`, `KV=tiered`, `PORT=`; remove with `install/uninstall.sh`.
In the chat, `/settings` lists every session, model and service setting (each `OLLAMA_INKLING_*` variable with its
effective value, default, source and whether the current setup uses it); `/settings kv` shows one group. Over HTTP:
`curl -s 127.0.0.1:11435/api/inkling/settings` (or POST `{"model": "inkling2-mini:oq25e"}`).

**In qwenara studio** (the author's local agent UI, not in this repo): `MODEL=inkling2-mini ./start.sh`, or pick "Inkling-2-Mini" in the
model picker (mode threshold, mtp or exact). Shim tests: `python3 -I -m unittest discover -s tests -p 'test_inkling_shim.py'`.

**Thinking penalties and MTP** (against a running server):
```
python3 -I runs/think_mtp_eval.py --port 11435 --model inkling2-mini:oq25e --label mine --out runs/mine.jsonl
runs/raw_identity.sh 11435 inkling2-mini:oq25e-exact /tmp/answer.txt      # answer text, penalties never apply here
```
Penalties: `OLLAMA_INKLING_THINK_BIAS=-2|off`, `OLLAMA_INKLING_THINK_MARKERS=paper|paper+line` (server env).

**A scratch test server (separate port, its own watchdog; check free RAM first: ~2.5 GB + budget + 2.5 GB margin)**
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

## oQ4e and web tools: where it stopped (2026-11-22)
Done: loader + cache support (`08dfffa`), web tools (`c67372a`), installer keeps installed settings (`70d9fed`);
oQ4e downloaded (all shard sha256s matched), imported as three tags, source shards deleted (the store copy is
what runs; `~/models/Inkling-2-Mini-oQ4e-mtp/mtp.safetensors` is kept for the draft tag). Not done:
1. **Reinstall the service** (`install/install.sh`; it keeps budget 2750, ctx 32768, KV tiered). Until then the
   installed build can neither load oQ4e nor answer the web endpoints; the studio launcher defaults to
   `--quant oq25e` and the shim and the Pi launcher leave the web tools out on that build.
2. **Quality and tuning on real weights** (one run at a time; compare with the oQ2.5e reference in
   `runs/kld-eval`: exact NLL 0.7909 over 1528 positions at a 2000 MB budget):
   `runs/inkling-kld -model inkling2-mini:oq4e -text runs/eval_text.txt -budget-mb 2000 -out runs/kld-oq4e -policies weight:0.05,weight:0.08,weight:0.12 -prefetch router`
   then the same exact run with `OLLAMA_INKLING_NVFP4=weight` (keep the mode with the lower NLL), prefetch N
   4/8/12 and budgets 2000/2750/3500 as free RAM allows. Expect slower decode than oQ2.5e at the same budget:
   ~45% fewer resident experts and ~1.5-1.8x the bytes per miss.
3. Then make oq4e the default (studio `QUANT`, `pi-inkling.sh`, `cmd/inkling-kld -model`), check `/web on`
   end to end, and record results in `runs/NOTES-oq4e.md`.

## Next steps

1. **Demo project** in the studio with Inkling as the agent (set aside for another session).
2. **Bigger expert budget**: measure 3-5 GB budgets with apps closed. It is the largest remaining speed lever,
   and it is also what MTP needs to pay off.
3. **Tiered KV on by default?** The 8K perplexity gate and the pinning check pass; the 32K needle test was skipped
   (needs ~9 GB free: `python3 -I runs/needle.py --floors 4,3 --budget-mb 1500`). Until then: `KV=tiered install/install.sh`.
4. **Expert-aware MTP**: verify cost grows with the experts the draft rows add; limiting the draft to rows whose
   experts are mostly resident, or prefetching for the draft rows, could make speculation pay at small budgets.
5. **Long-prefill speed**: prefill re-reads non-resident experts every chunk; a layer-major prefill or keeping
   prefill-hot experts longer would cut that.
6. **Penalty tuning**: a larger marker set from Inkling's own thinking traces (synthetic prompts), and a
   per-request switch (the studio's per-chat "bias" toggle has no effect on Inkling yet).
7. Ideas parked: HOBBIT-style low-bit fallback experts for dropped routes (only for a subset: all experts at
   1-bit would be ~4.8 GB), speculative slot writes for prefetch, relevance-aware KV demotion (phase 3).

## Known limits
- On base M-series chips the fused relative-attention kernels are unavailable; long prompts use smaller prefill
  chunks and are slower.
- The RAM gate keeps a 2.5 GB margin; with usual apps open it allows only ~1.2-1.5 GB of experts.
- Tiered KV caches issue no snapshots, so cross-slot prefix reuse recomputes.
- The Inkling tags are in the real Ollama store; stock Ollama 0.40.15 lists them but cannot run them (use port 11435).
- Inkling writes a hidden thinking segment even with think=false, so think-off answers are slow to start.
- The installed service has no RAM gate; the studio launcher does (`--preflight-json`).
