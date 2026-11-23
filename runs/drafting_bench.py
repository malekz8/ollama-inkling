#!/usr/bin/env python3
"""End-to-end decode speed of one model tag on a running fork server (speculative drafting or not).

    python3 -I runs/drafting_bench.py --port 11502 --model inkling2-mini:oq4e-mtp --label mtp-stock \
        --log runs/serve.log --out runs/drafting.jsonl

Runs a warm-up, then every prompt --reps times (greedy, thinking off, --tokens tokens). Per run it
records Ollama's decode tok/s and the text; when --log is the server's log, the newest
"speculative decode stats" line after each run (acceptance, average draft, rough caps). Rows go
to --out as JSON lines with the label, so several conditions (server restarts with other
settings) can be compared: --compare <label> reports how many runs match that label's text.
Use a scratch server (runs/guarded_serve.sh) and synthetic prompts only. Stdlib only.
"""

import argparse
import json
import re
import statistics
import time
import urllib.request

PROMPTS = [  # raw text the model continues (no chat template)
    "Write a Python function that parses a log file of lines like '2026-11-23 10:00:01 ERROR disk full' into a list of "
    "dicts with keys time, level and message, skipping malformed lines. Then show three unit tests for it.\n\n```python\n",
    "Implement an LRU cache class in Python with get and put in O(1), using a dict and a doubly linked list. Explain "
    "each method briefly.\n\n```python\nclass LRUCache:\n",
    "In JavaScript, write a debounce(fn, ms) helper with a cancel() method, then a short example that uses it on an "
    "input field's keyup event.\n\n```javascript\n",
]


def generate(base, model, prompt, tokens):
    # raw: every tag continues the same text (the -mtp tags have no chat template), so greedy speculative
    # decoding must reproduce plain decoding token for token, and speeds compare like for like
    body = json.dumps({"model": model, "prompt": prompt, "raw": True, "stream": False,
                       "options": {"num_predict": tokens, "temperature": 0, "seed": 1}}).encode()
    req = urllib.request.Request(base + "/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def last_spec_stats(log_path):
    if not log_path:
        return None
    try:
        lines = open(log_path, errors="replace").read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if "speculative decode stats" in line:
            out = {}
            for k in ("iterations", "drafted", "accepted", "acceptance", "avg_draft", "avg_accepted", "rough_caps"):
                m = re.search(rf'\b{k}=("?)([^ "]+)\1', line)
                if m:
                    try:
                        out[k] = float(m.group(2))
                    except ValueError:
                        out[k] = m.group(2)
            return out
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--log", help="the server's log file, for speculative decode stats")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", help="label whose texts this run's texts are compared with (same prompt)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    print(f"[{a.label}] warm-up (loads {a.model})...", flush=True)
    generate(base, a.model, "Say hello in five words.", 16)
    rows = []
    for rep in range(a.reps):
        for pi, prompt in enumerate(PROMPTS):
            seen = last_spec_stats(a.log)
            r = generate(base, a.model, prompt, a.tokens)
            time.sleep(0.5)                                  # let the runner write its stats line
            stats = last_spec_stats(a.log)
            row = {"label": a.label, "model": a.model, "prompt": pi, "rep": rep, "tokens": r["eval_count"],
                   "decode_tps": round(r["eval_count"] / (r["eval_duration"] / 1e9), 3), "text": r["response"],
                   "spec": stats if stats != seen else None}
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "text"}), flush=True)
    with open(a.out, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    tps = [r["decode_tps"] for r in rows]
    print(f"[{a.label}] decode tok/s median {statistics.median(tps):.2f} (runs {', '.join(f'{x:.2f}' for x in tps)})")
    if a.compare:
        ref = {}
        for line in open(a.out):
            r = json.loads(line)
            if r["label"] == a.compare:
                ref.setdefault(r["prompt"], r["text"])
        same = [r["text"] == ref.get(r["prompt"]) for r in rows if r["prompt"] in ref]
        prefix = []
        for r in rows:
            t, u = r["text"], ref.get(r["prompt"], "")
            n = next((i for i, (x, y) in enumerate(zip(t, u)) if x != y), min(len(t), len(u)))
            prefix.append(n / max(len(u), 1))
        print(f"[{a.label}] texts identical to {a.compare}: {sum(same)}/{len(same)}; "
              f"mean shared prefix {100 * statistics.mean(prefix):.0f}% of the reference text")


if __name__ == "__main__":
    main()
