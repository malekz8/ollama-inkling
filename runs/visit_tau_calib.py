#!/usr/bin/env python3
"""Per-visit threshold calibration for the threshold mode (weight rule).

Two steps:

  table   from a route trace (OLLAMA_INKLING_ROUTE_TRACE, threshold mode, the
          budget to calibrate for), per plan visit and candidate tau: missing
          routes read per token and the routing mass dropped per token. The
          residency is the one recorded in the trace (under its own policy), so
          the numbers are a first-order what-if.

  solve   given per-group KLD sensitivities (KLD per unit of dropped mass, from
          real-weight runs that raise one group's tau) and the table, pick a tau
          per visit that minimizes reads per token under a mean-KLD budget
          (greedy on marginal reads saved per KLD spent), and print the
          +vA-B=tau policy string.

  python3 -I runs/visit_tau_calib.py table runs/trace-oq4e-1g.bin --out runs/visit-tau-table.json
  python3 -I runs/visit_tau_calib.py solve runs/visit-tau-table.json --sens runs/visit-tau-sens.json --kld 0.01
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_tools as tt  # noqa: E402

TAUS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.25, 0.30]


def plan_index(h):
    """Plan visit index of (layer, pass), from the trace header."""
    layers, passes = h["layers"], h.get("passes", 1)
    start, end = h.get("loop_start") or 0, h.get("loop_end") or 0
    order = [(l, 0) for l in range(end if passes > 1 else layers)]
    for p in range(1, passes):
        order += [(l, p) for l in range(start, end)]
    if passes > 1:
        order += [(l, 0) for l in range(end, layers)]
    return {lp: i for i, lp in enumerate(order)}, order


def table(args):
    tr = tt.read_traces(args.traces, mode="threshold")
    h = tr.h
    index, order = plan_index(h)
    # Group records per (forward, seq, layer, pass): one visit of one forward.
    reads = defaultdict(lambda: defaultdict(float))
    dmass = defaultdict(lambda: defaultdict(float))
    dsq = defaultdict(lambda: defaultdict(float))
    tokens = set()
    groups, cur, key = [], [], None
    for r in tr.records:
        if r.rows != 1:
            continue  # decode steps only
        kk = (r.fwd, r.seq, r.layer, r.pss)
        if kk != key and cur:
            groups.append(cur)
            cur = []
        key = kk
        cur.append(r)
    if cur:
        groups.append(cur)
    for g in groups:
        v = index[(g[0].layer, g[0].pss)]
        for r in g:
            tokens.add((r.seq, r.pos, r.fwd))
        for tau in TAUS:
            need = set()
            for r in g:
                for j, e in enumerate(r.ids):
                    if (r.resid >> j) & 1:
                        continue
                    if tau <= 0 or r.w[j] >= tau:
                        need.add(e)
                    else:
                        dmass[v][tau] += r.w[j]
                        dsq[v][tau] += r.w[j] ** 2
            reads[v][tau] += len(need)
    n = max(1, len(tokens))
    out = {"tokens": n, "taus": TAUS, "visits": []}
    for v, (layer, pss) in enumerate(order):
        out["visits"].append({"visit": v, "layer": layer, "pass": pss,
                              "reads": [reads[v][t] / n for t in TAUS],
                              "dropped_mass": [dmass[v][t] / n for t in TAUS],
                              "dropped_sq": [dsq[v][t] / n for t in TAUS]})
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    at = TAUS.index(0.08)
    tot_r = sum(x["reads"][at] for x in out["visits"])
    tot_m = sum(x["dropped_mass"][at] for x in out["visits"])
    print(f"{n} decode tokens; at tau 0.08: {tot_r:.1f} reads/token, dropped mass {tot_m:.3f}/token")
    print("visit layer pass  reads@0  reads@.08  reads@.16  dmass@.08  dmass@.16")
    for x in out["visits"]:
        r, m = x["reads"], x["dropped_mass"]
        print(f"{x['visit']:5d} {x['layer']:5d} {x['pass']:4d}  {r[0]:7.2f}  {r[at]:9.2f}  {r[TAUS.index(0.16)]:9.2f}  {m[at]:9.3f}  {m[TAUS.index(0.16)]:9.3f}")


def solve(args):
    t = json.load(open(args.table))
    sens = json.load(open(args.sens))  # {"groups": [{"visits": [a, b], "kld_per_mass": s}, ...], "base_kld": k0, "base_tau": 0.08}
    taus = t["taus"]
    s_of = {}
    for g in sens["groups"]:
        for v in range(g["visits"][0], g["visits"][1] + 1):
            s_of[v] = g["kld_per_mass"]
    base_tau = sens.get("base_tau", 0.08)
    # KLD model: base KLD (measured at base_tau everywhere) plus, per visit,
    # s_v times the change of dropped mass from base_tau.
    b = taus.index(base_tau)
    choice = {x["visit"]: 0 for x in t["visits"]}  # start exact everywhere
    def kld_of(ch):
        k = sens["base_kld"]
        for x in t["visits"]:
            v = x["visit"]
            k += s_of.get(v, 0) * (x["dropped_mass"][ch[v]] - x["dropped_mass"][b])
        return k
    def reads_of(ch):
        return sum(x["reads"][ch[x["visit"]]] for x in t["visits"])
    # Greedy: repeatedly raise the tau step with the best reads saved per KLD added.
    while True:
        best, best_gain = None, 0.0
        k0 = kld_of(choice)
        for x in t["visits"]:
            v, i = x["visit"], choice[x["visit"]]
            if i + 1 >= len(taus):
                continue
            dr = x["reads"][i] - x["reads"][i + 1]
            dk = s_of.get(v, 0) * (x["dropped_mass"][i + 1] - x["dropped_mass"][i])
            if k0 + dk > args.kld or dr <= 0:
                continue
            gain = dr / max(dk, 1e-9)
            if gain > best_gain:
                best, best_gain = v, gain
        if best is None:
            break
        choice[best] += 1
    per = [taus[choice[x["visit"]]] for x in t["visits"]]
    spec, v = "", 0
    while v < len(per):
        e = v
        while e + 1 < len(per) and per[e + 1] == per[v]:
            e += 1
        spec += f"+v{v}" + (f"-{e}" if e > v else "") + f"={per[v]:g}"
        v = e + 1
    uni = sum(x["reads"][b] for x in t["visits"])
    print(f"predicted mean KLD {kld_of(choice):.4f} (budget {args.kld}), reads/token {reads_of(choice):.1f} vs {uni:.1f} at uniform {base_tau}")
    print("policy: weight:" + f"{base_tau:g}" + spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("table")
    a.add_argument("traces", nargs="+")
    a.add_argument("--out", default="runs/visit-tau-table.json")
    b = sub.add_parser("solve")
    b.add_argument("table")
    b.add_argument("--sens", required=True)
    b.add_argument("--kld", type=float, default=0.01)
    args = ap.parse_args()
    {"table": table, "solve": solve}[args.cmd](args)


if __name__ == "__main__":
    main()
