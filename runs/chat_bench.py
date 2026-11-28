#!/usr/bin/env python3
"""Real-chat decode speed through a fork server (the same request the studio shim sends, native API).

    python3 -I runs/chat_bench.py --port 11502 --model inkling2-mini:oq4e-mtp --label base \
        --efforts none,high --tokens 400 --reps 2 [--adapter pi] [--log runs/serve.log] --out runs/chat-bench.jsonl

Posts /api/chat with synthetic prompts (never the user's chats), greedy, think false for effort
"none" (Inkling still thinks, hidden, as the OpenAI endpoint's reasoning_effort none does) or the
effort name, and reports the server's own decode rate: eval_count / eval_duration (hidden
thinking included). Prefill is reported apart. Two warm-up requests per effort first, then every
prompt --reps times; the summary gives the pooled rate (tokens / decode time) and the mean and
stdev over runs. --adapter sets options.adapter (the Pi LoRA). --log is the server's log: the
summary adds the drafter's acceptance and tokens per round from its "speculative decode stats"
lines written during the bench. Rows go to --out as JSON lines with the label. Stdlib only.
"""

import argparse
import json
import os
import re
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
    "Write a Go function that merges overlapping intervals given as [][2]int, sorted or not, with a table-driven "
    "test.",
    "Summarize the trade-offs between optimistic and pessimistic locking in a database, with one short example "
    "of each in SQL.",
    "Write a bash script that finds the ten largest files under a directory, prints their sizes in human units, "
    "and skips .git folders. Explain each flag.",
    "A shop sells pens at 3 for $4 and notebooks at $2.50 each. Mia buys 10 pens and 4 notebooks and pays with a "
    "$50 bill. How much change does she get? Show the steps.",
]


def stream(base, model, prompt, effort, tokens, adapter="", temperature=0.0):
    think = False if effort == "none" else effort
    options = {"temperature": temperature, "seed": 1, "num_predict": tokens}
    if adapter:
        options["adapter"] = adapter
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "think": think, "options": options}).encode()
    req = urllib.request.Request(base + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    n, dur = out.get("eval_count", 0), out.get("eval_duration", 0) / 1e9
    msg = out.get("message", {})
    return {"tokens": n, "ttft_s": out.get("prompt_eval_duration", 0) / 1e9, "decode_s": dur,
            "tok_s": n / dur if dur > 0 else 0.0, "text": msg.get("content") or "",
            "thinking_chars": len(msg.get("thinking") or "")}


def spec_stats(log, offset):
    """Acceptance and tokens per round from the server log's speculative stats lines after offset."""
    if not log:
        return None
    try:
        with open(log, errors="replace") as f:
            f.seek(offset)
            text = f.read()
    except OSError:
        return None
    it = dr = ac = 0
    for line in text.splitlines():
        if "speculative decode stats" not in line:
            continue
        kv = dict(re.findall(r"(\w+)=([0-9.]+)", line))
        it += int(kv.get("iterations", 0))
        dr += int(kv.get("drafted", 0))
        ac += int(kv.get("accepted", 0))
    if not it:
        return None
    return {"rounds": it, "acceptance": ac / max(dr, 1), "tokens_per_round": (it + ac) / it, "drafts_per_round": dr / it}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e-mtp")
    ap.add_argument("--label", required=True)
    ap.add_argument("--efforts", default="none,high")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 greedy; real chats use the engine default 0.8")
    ap.add_argument("--log", default="")
    ap.add_argument("--out", default="runs/chat-bench.jsonl")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    efforts = a.efforts.split(",")
    for effort in efforts:
        for _ in range(2):
            stream(base, a.model, "Say hi in five words.", effort, 24, a.adapter, a.temperature)
    offset = os.path.getsize(a.log) if a.log and os.path.exists(a.log) else 0
    rows = []
    for rep in range(a.reps):
        for effort in efforts:
            for i, p in enumerate(PROMPTS[:a.prompts]):
                r = stream(base, a.model, p, effort, a.tokens, a.adapter, a.temperature)
                r.update(label=a.label, effort=effort, prompt=i, rep=rep, adapter=a.adapter, model=a.model, temperature=a.temperature,
                         time=time.strftime("%Y-%m-%dT%H:%M:%S"))
                rows.append(r)
                print("%-10s rep %d effort %-5s prompt %d: %4d tokens, %.2f tok/s, prefill %.1f s" % (
                    a.label, rep, effort, i, r["tokens"], r["tok_s"], r["ttft_s"]), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
    for effort in efforts:
        sel = [r for r in rows if r["effort"] == effort and r["tok_s"] > 0]
        if sel:
            tot = sum(r["tokens"] for r in sel) / sum(r["decode_s"] for r in sel)
            rates = [r["tok_s"] for r in sel]
            sd = statistics.stdev(rates) if len(rates) > 1 else 0.0
            print("%s effort %s: %.2f tok/s pooled, mean %.2f +- %.2f (sem %.2f), %d runs" % (
                a.label, effort, tot, statistics.mean(rates), sd, sd / len(rates) ** 0.5, len(sel)))
    st = spec_stats(a.log, offset)
    if st:
        print("%s drafter: %d rounds, acceptance %.2f, %.2f drafts and %.2f tokens per round" % (
            a.label, st["rounds"], st["acceptance"], st["drafts_per_round"], st["tokens_per_round"]))


if __name__ == "__main__":
    main()
