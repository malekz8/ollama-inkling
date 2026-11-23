#!/usr/bin/env python3
"""Check the live expert event feed against the expert cache counters.

Sends one synthetic prompt to a running fork server, polls
GET /api/inkling/experts?since=<forward>&resident=0 while it generates, and
checks that the per-token records add up to the decode totals and that
decode + prefill totals move exactly as ExpertCacheStats (the feed's "stats").

    python3 -I runs/expert_events_check.py --port 11502 --model inkling2-mini:oq4e

Run it against a scratch server (runs/guarded_serve.sh), never with a real chat.
Stdlib only. Exit status 0 when every check passes.
"""

import argparse
import json
import sys
import threading
import time
import urllib.request

PROMPT = "Count from one to twenty in words, separated by commas."
KEYS = ("routes", "misses", "loads", "dropped")


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        return json.load(r)


def generate(base, model, prompt, num_predict, out):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "think": False,
                       "options": {"num_predict": num_predict, "temperature": 0}}).encode()
    req = urllib.request.Request(base + "/api/generate", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            out["response"] = json.load(r)
    except Exception as e:  # reported by the caller
        out["error"] = repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e")
    ap.add_argument("--num-predict", type=int, default=48)
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument("--prompt", default=PROMPT)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    first = get(base, "/api/inkling/experts?limit=1&resident=0")
    since = first.get("forward", 0) if first.get("available") else 0
    base_totals = {k: first.get(k) or {} for k in ("decode", "prefill")}
    base_stats = first.get("stats") or {}
    print(f"before: available={first.get('available')} forward={since} note={first.get('note', '')!r}")

    result = {}
    t = threading.Thread(target=generate, args=(base, a.model, a.prompt, a.num_predict, result), daemon=True)
    t.start()
    records, polls, last, truncated = {}, 0, first, False
    while True:
        alive = t.is_alive()
        feed = get(base, f"/api/inkling/experts?since={since}&limit=1024&resident=0")
        polls += 1
        if feed.get("available"):
            truncated |= feed.get("truncated", False)
            for r in feed["records"]:
                records[(r["forward"], r["visit"])] = r
            since = max(since, feed["forward"])
            last = feed
        if not alive:
            break
        time.sleep(a.interval)
    if "error" in result:
        print("generate failed:", result["error"])
        return 2
    if not last.get("available"):
        print("feed never available:", last.get("note"))
        return 2

    ok = True

    def check(name, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(f"  {'ok ' if good else 'BAD'} {name}: {got} vs {want}")

    stats = last["stats"]
    dec = {k: last["decode"][k] - base_totals["decode"].get(k, 0) for k in KEYS + ("forwards", "tokens")}
    pre = {k: last["prefill"][k] - base_totals["prefill"].get(k, 0) for k in KEYS + ("forwards", "tokens")}
    st = {k: stats[k] - base_stats.get(k, 0) for k in KEYS + ("forwards", "tokens")}
    summed = {k: sum(r[k] for r in records.values()) for k in KEYS}
    forwards = sorted({f for f, _ in records})
    plan = len(last["plan"])
    print(f"{polls} polls, {len(records)} records over {len(forwards)} decode forwards "
          f"({plan} visits each), prefill {pre['tokens']} tokens in {pre['forwards']} forwards, "
          f"mode {last['mode']} {last.get('threshold', '')}, prefetch {last['prefetch']}")
    check("records cover every decode forward", len(forwards), dec["forwards"])
    check("records per forward", {len([1 for f2, _ in records if f2 == f]) for f in forwards} or {plan}, {plan})
    check("truncated", truncated, False)
    check("stats at latest forward", stats["at_forward"], last["forward"])
    for k in KEYS:
        check(f"sum of records' {k} == decode delta", summed[k], dec[k])
        check(f"decode + prefill {k} == stats delta", dec[k] + pre[k], st[k])
    check("decode + prefill tokens == stats delta", dec["tokens"] + pre["tokens"], st["tokens"])

    # Per-token view: hits / waited / prefetched / skipped / wasted.
    print("\n forward  hits  waited  prefetched  skipped  wasted  read_wait_ms")
    for f in forwards:
        rs = [r for (f2, _), r in records.items() if f2 == f]
        n = lambda key: sum(len(r[key]) for r in rs)
        print(f" {f:7d} {n('hit_ids'):5d} {n('waited_ids'):7d} {n('prefetched_ids'):11d} "
              f"{n('skipped_ids'):8d} {n('wasted_ids'):7d} {sum(r['read_wait_us'] for r in rs) / 1e3:13.1f}")
    print("\nresponse:", (result.get("response") or {}).get("response", "")[:200].replace("\n", " "))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
