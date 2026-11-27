#!/usr/bin/env python3
"""Real-chat decode speed through a fork server (the same request the studio shim sends, native API).

    python3 -I runs/chat_bench.py --port 11502 --model inkling2-mini:oq4e-mtp --label base \
        --efforts none,high --tokens 400 --out runs/chat-bench.jsonl

Posts /api/chat with synthetic prompts (never the user's chats), greedy, think false for effort
"none" (Inkling still thinks, hidden, as the OpenAI endpoint's reasoning_effort none does) or the
effort name, and reports the server's own decode rate: eval_count / eval_duration (hidden
thinking included). Prefill is reported apart. One warm-up request first. Rows go to --out as
JSON lines with the label. Stdlib only.
"""

import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = [
    "Write a Python function that parses log lines like '2026-11-23 10:00:01 ERROR disk full' into dicts with "
    "keys time, level and message, skipping malformed lines. Add three short unit tests.",
    "Explain how an LRU cache with O(1) get and put works, then implement it in Python with a dict and a doubly "
    "linked list.",
    "In JavaScript, write a debounce(fn, ms) helper with a cancel() method and show it on an input's keyup event.",
    "A train leaves at 09:40 and travels 210 km at 84 km/h, then waits 12 minutes and travels 95 km at 76 km/h. "
    "When does it arrive? Show the steps briefly.",
]


def stream(base, model, prompt, effort, tokens):
    think = False if effort == "none" else effort
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "think": think, "options": {"temperature": 0, "seed": 1, "num_predict": tokens}}).encode()
    req = urllib.request.Request(base + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    n, dur = out.get("eval_count", 0), out.get("eval_duration", 0) / 1e9
    msg = out.get("message", {})
    return {"tokens": n, "ttft_s": out.get("prompt_eval_duration", 0) / 1e9, "decode_s": dur,
            "tok_s": n / dur if dur > 0 else 0.0, "text": msg.get("content") or "",
            "thinking_chars": len(msg.get("thinking") or "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e-mtp")
    ap.add_argument("--label", required=True)
    ap.add_argument("--efforts", default="none,high")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--out", default="runs/chat-bench.jsonl")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    stream(base, a.model, "Say hi in five words.", "none", 16)
    rows = []
    for effort in a.efforts.split(","):
        for i, p in enumerate(PROMPTS[:a.prompts]):
            r = stream(base, a.model, p, effort, a.tokens)
            r.update(label=a.label, effort=effort, prompt=i, model=a.model, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            rows.append(r)
            print("%-10s effort %-5s prompt %d: %4d tokens, %.2f tok/s, prefill %.1f s" % (
                a.label, effort, i, r["tokens"], r["tok_s"], r["ttft_s"]), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    for effort in a.efforts.split(","):
        sel = [r for r in rows if r["effort"] == effort and r["tok_s"] > 0]
        if sel:
            tot = sum(r["tokens"] for r in sel) / sum(r["decode_s"] for r in sel)
            print("%s effort %s: %.2f tok/s overall (median %.2f), %d runs" % (
                a.label, effort, tot, statistics.median(r["tok_s"] for r in sel), len(sel)))


if __name__ == "__main__":
    main()
