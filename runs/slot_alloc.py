#!/usr/bin/env python3
"""Per-layer slot split that minimizes fetches for a route trace (offline what-if).

    python3 -I runs/slot_alloc.py runs/trace-oq4e-1g.bin --budget-mb 2000 --policy weight:0.08

Layers are independent in the replay (a route's fetch decision depends only on its
layer's residency), so this replays each layer alone for a range of slot counts,
then hands out slots greedily by fewest fetches per extra MB. It prints the
current split (allocateSlots, weighted by visits per layer) next to the greedy
one, with decode fetches per token for each, and writes the greedy split as a
comma-separated list (OLLAMA_INKLING_LAYER_SLOTS) with --out. Stdlib only.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_tools as tt  # noqa: E402


def layer_groups(tr):
    groups, cur, key = [], [], None
    for r in tr.records:
        kk = (r.fwd, r.seq, r.layer, r.pss)
        if kk != key and cur:
            groups.append(cur)
            cur = []
        key = kk
        cur.append(r)
    if cur:
        groups.append(cur)
    by_layer = {}
    for t, g in enumerate(groups, start=1):
        by_layer.setdefault(g[0].layer, []).append((t, g))
    return by_layer


def replay(groups, pol, slots, experts):
    order, pinned = tt.slot_order(None, experts, slots)
    b = tt.Bank(order, pinned, slots, "lru", 1.0)
    fetch, tokens = 0, set()
    for now, g in groups:
        need = set()
        decode = g[0].rows == 1
        for r in g:
            if decode:
                tokens.add((r.seq, r.pos, r.fwd))
            res = [e in b.slot_of for e in r.ids]
            f = tt.decide(pol, r.w, res)
            for j, e in enumerate(r.ids):
                if res[j] or f[j]:
                    need.add(e)
        missing = sorted(e for e in need if e not in b.slot_of)
        if decode:
            fetch += len(missing)
        b.install(missing, need, now)
        for e in need:
            b.touch(e, now)
    return fetch, len(tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--budget-mb", type=float, required=True)
    ap.add_argument("--policy", default="weight:0.08")
    ap.add_argument("--min-slots", type=int, default=8)
    ap.add_argument("--max-slots", type=int, default=72)
    ap.add_argument("--out")
    a = ap.parse_args()
    tr = tt.read_traces(a.traces)
    h = tr.h
    pol = tt.parse_policy(a.policy)
    layers, experts, eb = h["layers"], h["experts"], h["expert_bytes"]
    budget = int(a.budget_mb * 1e6)
    current = tt.allocate_slots(eb, tt.layer_weights(tr, None), budget, experts, h["top_k"])
    groups = layer_groups(tr)
    lo, hi = a.min_slots, max(a.max_slots, max(current) + 1)
    curve, ntok = {}, 1
    for l in range(layers):
        for s in range(lo, hi + 1):
            f, n = replay(groups.get(l, []), pol, s, experts)
            curve[l, s] = f
            ntok = max(ntok, n)
        print("layer %2d: fetches/token at %d..%d slots: %s" % (
            l, lo, hi, " ".join("%.2f" % (curve[l, s] / ntok) for s in range(lo, hi + 1, 4))), file=sys.stderr)
    # Greedy by marginal fetches saved per byte (curves are close to convex).
    slots = [lo] * layers
    used = sum(lo * eb[l] for l in range(layers))
    while True:
        best, gain = -1, 0.0
        for l in range(layers):
            if slots[l] >= hi or used + eb[l] > budget:
                continue
            g = (curve[l, slots[l]] - curve[l, slots[l] + 1]) / eb[l]
            if g > gain:
                best, gain = l, g
        if best < 0:
            break
        slots[best] += 1
        used += eb[best]

    def fetches(sl):
        return sum(curve[l, min(max(s, lo), hi)] for l, s in enumerate(sl)) / ntok

    print("policy %s, budget %.0f MB, %d decode tokens" % (pol["name"], a.budget_mb, ntok))
    print("current split (%d slots): %s -> %.1f fetches/token" % (sum(current), current, fetches(current)))
    print("greedy split  (%d slots): %s -> %.1f fetches/token" % (sum(slots), slots, fetches(slots)))
    if a.out:
        with open(a.out, "w") as f:
            f.write(",".join(str(s) for s in slots) + "\n")


if __name__ == "__main__":
    main()
