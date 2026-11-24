# Tiered KV with prefix-cache snapshots, oQ4e (2026-11-24)

## What changed

The tiered KV cache (`mlxrunner/cache/tiered.go`) now issues snapshots, so the prefix cache can page a
conversation back in after another one ran on the slot. Before this, every node in the trie lacked a tiered
snapshot. Inkling's recurrent conv states only restore at their own offset, so switching paths freed every cache
and re-prefilled from token 0.

- A snapshot holds the cache's whole state at its offset: the quantized runs, the bf16 tail and the pin state.
  The trie treats it like a sliding window's: Merge keeps the child, and Split gives the parent nothing.
- The runs are immutable and shared, counted with Go reference counts, so a capture copies no quantized data.
  The bf16 tail starts lazy: it is read from the live buffer, and the cache copies it out only before it
  overwrites, shifts (compaction) or drops those slots. Speculative decoding's per-draft-token captures are
  closed while still lazy and copy nothing.
- The pin state is a `pinCheckpoint`. It shares the classified states and spans (Truncate now clips or copies
  them instead of writing in place) and holds its own handles on ids that have not been read back yet, so
  capturing never synchronizes. One sequence's caches share one checkpoint per offset.
- Restore(snapshot, target) replaces the state and then rewinds live to target. That is bit-identical at the
  snapshot's offset; below it, the result is the same as a live rewind (tiers only move down).
- `CanMergeWithoutCopy` treats tiered like the rotating and recurrent caches (child != nil).

Tests (`go test ./mlx/ ./mlxrunner/ ./mlxrunner/cache/ ./mlxrunner/model/inkling2/ ./cmd/inkling-kld/
./create/... ./model/renderers/`: all pass):
- `mlxrunner/cache/tiered_snapshot_test.go`, each with and without pins. Bit-identical resume into a fresh cache
  and into the issuing cache after it moved on; interior prefill captures match a run whose prefill stopped
  there; the lazy tail survives a rewind and an overwrite; a peer restores a still-lazy snapshot, and the
  snapshot outlives its issuer's Free; restore below the offset equals a live rewind; the speculation pattern
  leaves no lazy snapshots and copies nothing; layers share one pin checkpoint, including pending ids; and the
  Merge/Split semantics. Mutation checks: disabling the pin restore, the compaction copy-out or the write
  copy-out each fails 3-4 of these tests.
- `mlxrunner/prefix_cache_tiered_test.go` uses real tiered caches, with and without pins, in Inkling's layout
  (window + tiered visits, recurrent states). Agent conversation A, then unrelated conversation B on the same
  slot, then A's next turn: it resumes at 146 of 150 prompt tokens, and the KV history is bit-identical to a run
  that never left A. A second slot borrows 184 tokens from the first. With the old tiered.go the same test
  resumes at 0 (fails).
- The existing prefix-cache tests are unchanged. `TestTieredChunkAndSnapshots` now expects snapshots.

## Gate 1: 8K perplexity / KLD, oQ4e (pass)

`runs/inkling-kld -model inkling2-mini:oq4e -text runs/long_text.txt -ctx 8192 -max-tokens 8192 -kv bf16,tiered
-kv-floor 4 -score-last 256 -score-at 2048,5120 -buckets 1024,3072 -budget-mb 900 -chunk-scratch-mb 256
-policies exact -prefetch off -out runs/kld-oq4e-kv8k` (log `runs/kld-oq4e-kv8k.log`).

Exact experts, so only the KV differs. The tiers are the service defaults (recent 256, q8 to 4K, q4 to 12K,
floor 4, pins system+user). The budget is 900 MB because the RAM gate refused 1200 MB (7.04 GB reclaimable). It
affects speed only.

| KV | mean KLD | p95 | top-1 | ppl vs bf16 | positions 1024-3072 | 3072- | global KV at 8K | ms/token |
|---|---|---|---|---|---|---|---|---|
| bf16 (reference) | 0 | 0 | 100% | 0 | | | 268.4 MB | 271 |
| bf16 (replay) | 0 | 0 | 100% | 0 | | | 268.4 MB | 274 |
| tiered f4 | 0.00173 | 0.0085 | 96.1% | -0.55% | KLD 0.00149, -0.57% | KLD 0.00185, -0.54% | 114.5 MB (bf16 10.5, q8 66.8, q4 37.2) | 292 |

The gate is mean KLD <= 0.01 or perplexity within +0.5%. It passes on both counts. The reference tail mass is
0.13 (docs and code text), so the KLD is a lower bound. Tiered decode is ~7% slower teacher-forced at 8K (the
runs are dequantized each step).

## Not run yet (paused at the user's request, 2026-11-24 ~11:00)

- **Pinned chat gate** (`runs/chat_eval.jsonl`, 7.2K tokens, `-kv bf16,tiered -kv-pin none,system+user`): started
  and stopped cleanly with SIGINT during the reference pass, so there are no numbers. Command (gate: need 6.95 GB):
  `runs/inkling-kld -model inkling2-mini:oq4e -chat runs/chat_eval.jsonl -ctx 8192 -kv bf16,tiered -kv-floor 4
  -kv-pin none,system+user -budget-mb 900 -chunk-scratch-mb 256 -policies exact -prefetch off -out runs/kld-oq4e-chat-pin`
  (~15 min). The phase 2 oQ2.5e result with harsher tiers (KLD 0.0019 pinned) suggests it will pass.
- **Needle at 16K**: `python3 -I runs/needle.py --binary runs/inkling-kld --floors 4 --max-chars 39500
  --budget-mb 900 --out runs/needle-16k -- -chunk-scratch-mb 256`. 60K chars came to 24.6K tokens, so 39.5K chars
  is about 16K. Check the gate with `--dry-run` first: at 24.6K it needed 7.97 GB, and 16K should need ~7.4 GB.
  32K needs ~9 GB free, which this Mac does not have with the desktop apps open.
- **8-turn speed through a server** (`runs/tiered_turns_bench.py`, new). This is a synthetic agent chat with an
  unrelated chat interleaved before turn 6, so that turn needs a page-in. Run it once per scratch server:
  new binary with `OLLAMA_INKLING_KV=tiered`, new binary with bf16, and the installed old binary
  (`~/.local/ollama-inkling/bin/ollama`) with tiered, for the before/after. Example:
  `OLLAMA_INKLING_KV=tiered zsh runs/guarded_serve.sh 11502 <budget> threshold runs/serve-tiered.log`, then
  `python3 -I runs/tiered_turns_bench.py --port 11502 --model inkling2-mini:oq4e-mtp --label tiered-new
  --log runs/serve-tiered.log`. Budget: as large as the gate allows (~2.5 GB server + budget + 2.5 GB margin
  within reclaimable; 2750 is the service setting). Also record runner RSS: snapshots keep a conversation's
  older quantized runs alive after the live cache rebuilds them (up to the quantized KV size per retained
  snapshot: ~115 MB at 8K, ~0.35 GB at 32K). Eviction under memory pressure frees them, but the peak should be
  measured.
- **Service reinstall**: the installed service already sets `OLLAMA_INKLING_KV=tiered`, but it runs the old
  binary (no snapshots). `KV=tiered install/install.sh` would ship the new one. It restarts :11435, so ask the
  user first. Not done.
