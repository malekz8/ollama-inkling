# Inkling-2-Mini on a 16 GB Mac: fork report (2026-11-21, oQ4e and web tools 2026-11-22)

Fork of Ollama v0.40.17, branch `inkling-ssd` (`6ed5c90`..HEAD).
Models: `mlx-community/Inkling-2-Mini-oQ4e-mtp` (default since 2026-11-22; 16.85 GB; NVFP4 experts in layers 0-19,
affine 4-bit in 20-23; imported as `inkling2-mini:oq4e`, `:oq4e-exact`, `:oq4e-mtp`) and
`mlx-community/Inkling-2-Mini-oQ2.5e-mtp` (11.5 GB; `inkling2-mini:oq25e`, `:oq25e-exact`, `:oq25e-mtp`). 26.4B total,
3.4B active; 128 experts x 24 layers, top-8; layers 6-17 run 3 times per token. Measurements: `runs/NOTES-sweeps.md`
(oQ2.5e), `runs/NOTES-oq4e.md` (oQ4e). Design details: `INKLING.md`, `PREFETCH-DESIGN.md`.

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
| 21 | Tiered KV snapshots: whole-state snapshots (shared runs, lazy bf16 tail, pin checkpoint) so the prefix cache pages tiered conversations back in | done, not installed yet | bit-identical resume (tests); oQ4e 8K gate with service tiers: mean KLD 0.0017, ppl -0.55%, global KV 268 -> 115 MB; interrupted agent turn resumes at 146/150 tokens instead of 0 (test). `runs/NOTES-tiered-kv-snapshots.md` |
| 12 | Tolerant watchdogs (stop only after 5 s of critical pressure), guarded test launcher | done | |
| 13 | Thinking-only penalties: 46 overthinking-marker tokens at -2, only inside `<\|content_thinking\|>` (generic sampler gate, speculation-aware) | done, on by default | markers/100 thinking words 2.31 -> 1.43 and 3.95 -> 2.37; code prompt finished in 425 tokens instead of hitting 1000; answers outside thinking byte-identical |
| 14 | MTP drafting: bundled DSpark drafter imported (`inkling2-mini:oq25e-mtp`) | done, optional tag | acceptance ~0.5; only +3% decode at 1.2 GB (each verify row pulls more experts off the SSD) |
| 20 | SSD-aware drafting: draft rows of a verify forward reuse experts that are resident or read for an earlier row, read others only at weight >= 0.15; acceptance stops at a draft row that dropped > 0.2 extra mass per visit (`expert_draft_rows.go`, `mlxrunner/speculate.go`) | done, default for `-mtp` tags | oQ4e, greedy coding prompts: 7.57 -> 11.33 tok/s at 2250 MB, 8.06 -> 11.28 at 2750 MB (stock drafter 8.37 / 9.16); teacher-forced KLD 0.023 vs 0.008 for plain threshold; `OLLAMA_INKLING_DRAFT_TAU=off` restores exact verify rows. `runs/drafting_bench.py`, `runs/drafting-20261123.jsonl`, `runs/kld-draft-2250/`. The unsloth `dspark-Inkling-2-Mini-Q8_0.gguf` is this same drafter (bit-identical F32 tensors), only Q8-packed |
| 15 | Installed beside stock Ollama: LaunchAgent on 127.0.0.1:11435 with a runner watchdog, uninstall script | done, installed | stock Ollama.app on 11434 untouched |
| 17 | oQ4e (NVFP4 experts in layers 0-19, affine 4-bit in 20-23) in the oQ loader and the SSD cache; `OLLAMA_INKLING_NVFP4=act\|weight` | done, default | exact: 4.0% lower perplexity than oQ2.5e (NLL 0.7499 vs 0.7909); service setting (2750 MB, threshold 0.08, prefetch N 4): 135 ms/token, +0.9% vs exact, MLX peak 4.7 GB; `act` beats weight-only by 0.4% |
| 19 | Prefetch N from the expert size (4 for experts over 4 MB, else 8), and the scheduler sizes oQ loads by what stays resident (not the 15 GB of files) | done | oQ4e: same speed as N 8 with 35-50% fewer SSD reads and 1.9-2.6 GB less peak |
| 18 | Web tools: `/api/inkling/web_search` (DuckDuckGo, no key) and `/api/inkling/web_fetch` (public pages only); `/web on` in `ollama run`, studio shim, Pi extension | done, installed | oQ4e on the service answered a current-version question by itself (search, fetch, cited URL) through the studio shim and through Pi in its sandbox |
| 16 | qwenara studio entry (the author's local coding-agent UI, not in this repo) `inkling2-mini` (threshold / mtp / exact) through `serve-inkling-ollama.sh` + `inkling_shim.py` | done | studio-shaped streaming request: thinking, tool call, tool-result round all correct |

Typical speed today (oQ4e, service budget 2750 MB, Chrome closed): 135 ms/token teacher-forced (~7.4 tok/s),
MLX peak 4.7 GB; a web-search answer (search + fetch + answer, ~4.9K prompt tokens) took ~2 min including the load.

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
OLLAMA_HOST=127.0.0.1:11435 ~/.local/ollama-inkling/bin/ollama run inkling2-mini:oq4e        # or :oq4e-mtp, :oq4e-exact, :oq25e (oQ2.5e)
```
It has a fixed 2.5 GB expert budget (since 2026-11-22; was 1.5) and no RAM gate of its own (its watchdog stops the model runner after 5 s of
critical pressure), so check free RAM (~6 GB needed) before a long session. Log: `~/Library/Logs/ollama-inkling.log`.
Settings: re-run `install/install.sh` with `BUDGET_MB=`, `CTX=`, `KV=tiered`, `PORT=`; remove with `install/uninstall.sh`.
In the chat, `/settings` lists every session, model and service setting (each `OLLAMA_INKLING_*` variable with its
effective value, default, source and whether the current setup uses it); `/settings kv` shows one group. Over HTTP:
`curl -s 127.0.0.1:11435/api/inkling/settings` (or POST `{"model": "inkling2-mini:oq4e"}`).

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
OLLAMA_HOST=127.0.0.1:11502 ./ollama run inkling2-mini:oq4e       # in another terminal
```
The launcher stops only its own server after 5 s of critical memory pressure. Stop it with Ctrl-C.
Options are environment variables set before the launcher, for example:
- `OLLAMA_INKLING_EXPERT_MODE=exact|threshold|fast`, `OLLAMA_INKLING_THRESHOLD=0.08`, `OLLAMA_INKLING_THRESHOLD_RULE=weight|mass|rank`
- `OLLAMA_INKLING_PREFETCH=off|router|cooc|both`, `OLLAMA_INKLING_PREFETCH_N=8`
- `OLLAMA_INKLING_KV=tiered`, `OLLAMA_INKLING_KV_FLOOR=4`, `OLLAMA_INKLING_KV_PIN=system,user`
- `OLLAMA_INKLING_MEMLOG=1` (per-visit memory log), `OLLAMA_DEBUG=1` (cache hit-rate stats)

**Measure quality vs exact (KLD tool; has its own RAM gate)**
```
runs/inkling-kld -model inkling2-mini:oq25e -text runs/eval_text.txt -budget-mb 1500 -out runs/kld-eval -ref runs/kld-eval/ref.bin \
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

## Web tools
`/web on` in `ollama run`; on by default in the studio shim (`WEB=0 ./serve-inkling-ollama.sh` turns them off) and in
`install/pi-inkling.sh` (`WEB=0`). Server: `curl -s 127.0.0.1:11435/api/inkling/web_search -d '{"query": "..."}'`,
`.../web_fetch -d '{"url": "https://..."}'`. Backend: `WEB=duckduckgo|ollama|off install/install.sh` (ollama is the
cloud search and needs credits). Clients older than the service just do not offer the tools.

## Next steps

1. **Demo project** in the studio with Inkling as the agent (set aside for another session).
1b. **oQ4e: budget 3500 MB** (refused by the RAM gate with 9.16 GB reclaimable) and the 8K tiered-KV gate on oQ4e
   are not measured; `runs/NOTES-oq4e.md` has the commands' shape.
2. **Bigger expert budget**: measure 3-5 GB budgets with apps closed. It is the largest remaining speed lever,
   and it is also what MTP needs to pay off.
3. **Tiered KV with snapshots in the service**: the oQ4e 8K gate passes (`runs/NOTES-tiered-kv-snapshots.md`). Left: the
   pinned chat gate on oQ4e, the 16K needle test, the 8-turn server speed table (`runs/tiered_turns_bench.py`), then
   `KV=tiered install/install.sh` (restarts :11435; ask first). Commands are in the note. 32K needle needs ~9 GB free.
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
- Tiered KV snapshots (2026-11-24) are in the source but not in the installed service yet (it runs tiered KV on the older binary, so a conversation that another one interrupted re-prefills from 0). Snapshots keep a conversation's older quantized runs alive (up to its quantized KV size each) until eviction.
- The Inkling tags are in the real Ollama store; stock Ollama 0.40.15 lists them but cannot run them (use port 11435).
- Inkling writes a hidden thinking segment even with think=false, so think-off answers are slow to start.
- The installed service has no RAM gate; the studio launcher does (`--preflight-json`).
