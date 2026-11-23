#!/usr/bin/env python3
"""Does the live expert feed slow decoding down? Interleaved A/B on one running fork server.

    python3 -I runs/expert_events_bench.py --port 11502 --model inkling2-mini:oq4e --reps 3

Conditions, run in turn (A B A B ...) so drift (thermals, page cache) hits both alike:
  unwatched   nobody reads /api/inkling/experts: the recorder is paused (EXPERT-EVENTS.md)
  watched     a poller reads it every 250 ms with resident=0, like the studio's Experts panel while busy
Each run: one greedy /api/generate of --tokens tokens on the same synthetic prompt. Reports decode
tok/s from Ollama's eval_count/eval_duration, the poller's request times and response sizes, and
checks that the outputs are identical (the feed must not change what the model writes).

Before a "watched" run the poller starts 2 s early, so recording is on from the first token; after
it, the script waits for the recorder's idle pause (10 s) so the next "unwatched" run really is.
Use a scratch server (runs/guarded_serve.sh) and never a real chat. Stdlib only.
"""

import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPT = ("Write a short Python function that checks whether a string is a palindrome, ignoring case and "
          "punctuation, then explain it in three sentences.")
IDLE_S = 10.5


def generate(base, model, tokens):
    body = json.dumps({"model": model, "prompt": PROMPT, "stream": False, "think": False,
                       "options": {"num_predict": tokens, "temperature": 0, "seed": 1}}).encode()
    req = urllib.request.Request(base + "/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


class Poller(threading.Thread):
    def __init__(self, base, period=0.25):
        super().__init__(daemon=True)
        self.base, self.period, self.stop = base, period, threading.Event()
        self.since, self.times, self.sizes, self.records = 0, [], [], 0

    def run(self):
        while not self.stop.is_set():
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(f"{self.base}/api/inkling/experts?resident=0&limit=64&since={self.since}", timeout=10) as r:
                    data = r.read()
                self.times.append((time.perf_counter() - t0) * 1000)
                self.sizes.append(len(data))
                j = json.loads(data)
                if j.get("available"):
                    if j["forward"] < self.since:
                        self.since = 0
                    self.records += len(j.get("records") or [])
                    self.since = j["forward"]
            except Exception as e:  # noqa: BLE001
                print("poll error:", e)
            self.stop.wait(max(0.0, self.period - (time.perf_counter() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--json", help="write the raw rows here")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    print("warm-up run (loads the model, fills the page cache)...", flush=True)
    generate(base, a.model, 16)
    time.sleep(IDLE_S)

    rows, texts = [], {}
    for rep in range(a.reps):
        for cond in ("unwatched", "watched"):
            poller = None
            if cond == "watched":
                poller = Poller(base)
                poller.start()
                time.sleep(2.0)
            r = generate(base, a.model, a.tokens)
            if poller:
                poller.stop.set()
                poller.join()
            tps = r["eval_count"] / (r["eval_duration"] / 1e9)
            row = {"rep": rep, "cond": cond, "tokens": r["eval_count"], "decode_tps": round(tps, 3),
                   "prefill_tps": round(r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1) / 1e9, 1e-9), 1)}
            if poller:
                row.update(polls=len(poller.times), poll_ms_median=round(statistics.median(poller.times), 2) if poller.times else None,
                           poll_ms_max=round(max(poller.times), 2) if poller.times else None,
                           poll_kb_median=round(statistics.median(poller.sizes) / 1024, 1) if poller.sizes else None,
                           records=poller.records)
            rows.append(row)
            texts.setdefault(cond, []).append(r["response"])
            print(json.dumps(row), flush=True)
            time.sleep(IDLE_S)                       # let the recorder pause before the next run

    print()
    for cond in ("unwatched", "watched"):
        v = [r["decode_tps"] for r in rows if r["cond"] == cond]
        print(f"{cond:10s} decode tok/s  median {statistics.median(v):.2f}  runs {', '.join(f'{x:.2f}' for x in v)}")
    u = statistics.median(r["decode_tps"] for r in rows if r["cond"] == "unwatched")
    w = statistics.median(r["decode_tps"] for r in rows if r["cond"] == "watched")
    print(f"watched vs unwatched: {100 * (w / u - 1):+.1f}%")
    same = len({t for ts in texts.values() for t in ts}) == 1
    print("outputs identical across all runs:", same)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": rows, "identical": same}, f, indent=1)


if __name__ == "__main__":
    main()
