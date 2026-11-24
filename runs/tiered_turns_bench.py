#!/usr/bin/env python3
"""Multi-turn agent chat against a running fork server: time to first byte and decode speed per turn.

    python3 -I runs/tiered_turns_bench.py --port 11502 --model inkling2-mini:oq4e-mtp --label tiered \
        --log runs/serve.log --out runs/tiered-turns.jsonl

Drives one synthetic agent conversation the way a harness sends it: every turn re-sends the whole
history with the previous reply re-rendered (content only, thinking dropped) plus a synthetic tool
result, so each prompt diverges right after the previous one. Before turn --interrupt-at an unrelated
short chat runs on the same server (another conversation on the single slot), so that turn has to page
the agent conversation back in from the prefix cache. Per turn it records the time to the first
streamed byte (thinking or content), Ollama's prompt_eval_count / prompt_eval_cached_count, and the
decode tok/s (eval_count / eval_duration). Synthetic text only; stdlib only.
"""

import argparse
import json
import random
import time
import urllib.request

SYSTEM = (
    "You are a careful coding agent working in a small Python repository. Use the tools when you need to "
    "look at files or run commands, keep answers short, and explain each change in one sentence. "
    "Never invent file contents: read them first. When the task is done, say DONE on its own line.\n"
    + "\n".join(f"Rule {i}: keep function {chr(97 + i % 26)}_{i} pure, typed and documented; tests live in tests/test_{i % 7}.py."
                for i in range(40))
)
TASK = ("The function parse_log in logtool/parse.py drops lines whose level is lowercase. Find the bug, fix it, "
        "and add a regression test. Start by listing the repository.")
SIDE_SYSTEM = "You are a terse assistant. Answer in one short sentence."
SIDE_USER = "Name three rivers in Europe and one fact about each."


def tool_result(turn, rng):
    """A synthetic tool output of ~700 tokens: a file listing or a source file."""
    lines = [f"$ step {turn}: cat logtool/module_{turn}.py"]
    for i in range(55):
        name = f"fn_{turn}_{i}"
        lines.append(f"def {name}(line: str, level: str = 'INFO') -> dict:  # {rng.randint(1000, 9999)}")
        lines.append(f"    return {{'level': level.upper(), 'msg': line[{i % 9}:], 'n': {rng.randint(1, 500)}}}")
    return "\n".join(lines)


def chat(base, model, messages, num_predict, seed):
    body = json.dumps({"model": model, "messages": messages, "stream": True,
                       "options": {"num_predict": num_predict, "temperature": 0, "seed": seed}}).encode()
    req = urllib.request.Request(base + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    content, thinking, final = [], [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            if not raw.strip():
                continue
            msg = json.loads(raw)
            m = msg.get("message") or {}
            if first is None and (m.get("content") or m.get("thinking")):
                first = time.monotonic() - t0
            content.append(m.get("content") or "")
            thinking.append(m.get("thinking") or "")
            if msg.get("done"):
                final = msg
    total = time.monotonic() - t0
    ec, ed = final.get("eval_count", 0), final.get("eval_duration", 0)
    return {
        "ttfb_s": round(first if first is not None else total, 3),
        "total_s": round(total, 3),
        "prompt_eval_count": final.get("prompt_eval_count"),
        "prompt_cached": final.get("prompt_eval_cached_count"),
        "eval_count": ec,
        "decode_tok_s": round(ec / (ed / 1e9), 2) if ed else None,
        "content": "".join(content),
        "thinking_chars": len("".join(thinking)),
    }


def tier_line(log_path, since):
    """The newest 'inkling tiered KV' log line written after byte offset since."""
    if not log_path:
        return None
    try:
        with open(log_path, errors="replace") as f:
            f.seek(since)
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if "inkling tiered KV" in line or "cache hit" in line or "cache miss" in line:
            return line[-300:]
    return None


def log_size(path):
    try:
        with open(path, "rb") as f:
            return f.seek(0, 2)
    except OSError:
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e-mtp")
    ap.add_argument("--label", required=True)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--interrupt-at", type=int, default=6, help="run an unrelated chat before this turn (0: never)")
    ap.add_argument("--num-predict", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--log", help="the server's log, for the cache hit lines")
    ap.add_argument("--out", default="runs/tiered-turns.jsonl")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    rng = random.Random(a.seed)

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    rows = []
    for turn in range(1, a.turns + 1):
        if turn == a.interrupt_at:
            mark = log_size(a.log)
            side = chat(base, a.model, [{"role": "system", "content": SIDE_SYSTEM},
                                        {"role": "user", "content": SIDE_USER}], 48, a.seed)
            side.update(label=a.label, turn=f"side-before-{turn}", cache_line=tier_line(a.log, mark))
            print(json.dumps({k: v for k, v in side.items() if k != "content"}), flush=True)
            rows.append(side)
        mark = log_size(a.log)
        r = chat(base, a.model, messages, a.num_predict, a.seed)
        r.update(label=a.label, turn=turn, cache_line=tier_line(a.log, mark))
        print(json.dumps({k: v for k, v in r.items() if k != "content"}), flush=True)
        rows.append(r)
        # Harness re-render: the reply's content only (thinking dropped), then a tool result.
        messages.append({"role": "assistant", "content": r["content"].strip() or "Let me look at the files."})
        messages.append({"role": "user", "content": "Tool result:\n" + tool_result(turn, rng)})
    with open(a.out, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
