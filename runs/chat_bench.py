#!/usr/bin/env python3
"""Real-chat decode speed through a fork server's OpenAI endpoint (what the studio shim sends).

    python3 -I runs/chat_bench.py --port 11502 --model inkling2-mini:oq4e-mtp --label base \
        --efforts none,high --tokens 400 --out runs/chat-bench.jsonl

Streams /v1/chat/completions with synthetic prompts (never the user's chats), greedy, and times
decode from the first streamed token to the last: tok/s = (completion_tokens - 1) / that time.
Prefill (time to first token) is reported apart. One warm-up request first. Rows go to --out
as JSON lines with the label. Stdlib only.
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
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "seed": 1, "max_tokens": tokens, "reasoning_effort": effort, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    start = time.time()
    first = last = None
    usage, pieces, chunks = {}, [], 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                text = (d.get("content") or "") + (d.get("reasoning") or d.get("reasoning_content") or "")
                if text:
                    now = time.time()
                    first = first or now
                    last = now
                    chunks += 1
                    pieces.append(d.get("content") or "")
    n = usage.get("completion_tokens", chunks)
    dec = (last - first) if first and last and last > first else 0
    return {"tokens": n, "ttft_s": (first or time.time()) - start, "decode_s": dec,
            "tok_s": (n - 1) / dec if dec > 0 and n > 1 else 0.0, "text": "".join(pieces)}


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
            print("%-10s effort %-5s prompt %d: %4d tokens, %.2f tok/s, ttft %.1f s" % (
                a.label, effort, i, r["tokens"], r["tok_s"], r["ttft_s"]), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    for effort in a.efforts.split(","):
        sel = [r for r in rows if r["effort"] == effort and r["tok_s"] > 0]
        if sel:
            tot = sum(r["tokens"] - 1 for r in sel) / sum(r["decode_s"] for r in sel)
            print("%s effort %s: %.2f tok/s overall (median %.2f), %d runs" % (
                a.label, effort, tot, statistics.median(r["tok_s"] for r in sel), len(sel)))


if __name__ == "__main__":
    main()
