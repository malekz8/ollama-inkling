#!/usr/bin/env python3
"""Offline analysis of Inkling2 route traces (OLLAMA_INKLING_ROUTE_TRACE).

Pure stdlib (numpy is not needed). Trace format: see
mlxrunner/model/inkling2/route_trace.go. Records hold the model's true top-k
per (token row, MoE visit), heaviest first, with normalized weights.

Commands (all take one or more trace files; records of several files are
concatenated with their sequence ids kept apart):

  summary      header, tokens, sequences, residency seen in the trace
  concentration  top-1..top-k weights, cumulative mass curves
  locality     P(chosen at t+1 | chosen at t), reuse distances, working sets
  loop         overlap of the chosen sets between loop passes of a core layer
  crosslayer   co-occurrence lift between consecutive visits, and how well
               the previous visit predicts the next one
  skew         per-layer mass share of the top-N experts, Gini, hot-set
               stability across sequences (or halves)
  all          every analysis above
  simulate     replay the trace against a resident set and policies
  plan         write a plan.json (slots per layer, pinned and warm experts)
               that maximizes the resident routing mass for a budget
  cooc         write the co-occurrence warm start for the runner's prefetch
               (OLLAMA_INKLING_PREFETCH_COOC): per plan visit v and distance
               d <= --depth, how often expert b followed expert a at visit
               v+d in the same token

Examples:
  python3 -I runs/trace_tools.py all runs/trace-exact-2500.bin
  python3 -I runs/trace_tools.py simulate runs/trace-exact-2500.bin --budget-mb 2500 \
      --policies exact,drop,weight:0.05,mass:0.1,rank:2 --refill lru,lfu --init ids,mass
  python3 -I runs/trace_tools.py plan runs/trace-calib.bin --budget-mb 2500 --out plan.json
  python3 -I runs/trace_tools.py cooc runs/trace-calib.bin --depth 1 --out runs/cooc-calib.json
"""
import argparse
import bisect
import json
import math
import struct
import sys
from collections import Counter, defaultdict

MODES = {0: "fast", 1: "exact", 2: "threshold"}


# ---------------------------------------------------------------- reading

class Trace:
    def __init__(self, header, records):
        self.h = header
        self.records = records  # list of Rec

    @property
    def k(self):
        return self.h["top_k"]


class Rec:
    __slots__ = ("seq", "pos", "fwd", "layer", "pss", "row", "flags", "resid", "kept", "rows", "ids", "w")

    def __init__(self, seq, pos, fwd, layer, pss, row, flags, resid, kept, rows, ids, w):
        self.seq, self.pos, self.fwd, self.layer, self.pss = seq, pos, fwd, layer, pss
        self.row, self.flags, self.resid, self.kept, self.rows = row, flags, resid, kept, rows
        self.ids, self.w = ids, w


def read_header(f):
    base = f.read(32)
    if len(base) < 32 or base[:4] != b"IKRT":
        raise SystemExit("not an Inkling route trace")
    (version, hsize, rsize, k, experts, layers, passes, lstart, lend, mode) = struct.unpack_from("<10H", base, 4)
    (scale,) = struct.unpack_from("<f", base, 24)
    rest = f.read(hsize - 32)
    per = list(struct.unpack_from("<%dI" % layers, rest, 0))
    return {"version": version, "header_size": hsize, "record_size": rsize, "top_k": k, "experts": experts,
            "layers": layers, "passes": passes, "loop_start": None if lstart == 0xFFFF else lstart,
            "loop_end": lend, "mode": MODES.get(mode, str(mode)), "route_scale": scale, "expert_bytes": per}


def read_traces(paths, mode=None):
    """Concatenate traces; mode keeps only records of that mode (exact, threshold, fast)."""
    want = None if mode is None else {v: k for k, v in MODES.items()}[mode]
    header, records, seq_base = None, [], 0
    for path in paths:
        with open(path, "rb") as f:
            h = read_header(f)
            if header is None:
                header = h
            elif {k: v for k, v in h.items() if k != "mode"} != {k: v for k, v in header.items() if k != "mode"}:
                raise SystemExit("%s: trace of another model" % path)
            k = h["top_k"]
            fmt = struct.Struct("<3I6BH%dB%df" % (k, k))
            data = f.read()
        if len(data) % h["record_size"]:
            print("warning: %s ends with a partial record" % path, file=sys.stderr)
            data = data[: len(data) - len(data) % h["record_size"]]
        top = seq_base
        for t in fmt.iter_unpack(data):
            if want is not None and t[6] >> 1 != want:
                continue
            seq = t[0] + seq_base
            top = max(top, seq + 1)
            records.append(Rec(seq, t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10:10 + k], t[10 + k:]))
        seq_base = top
    if header is None:
        raise SystemExit("no traces given")
    return Trace(header, records)


def tokens_of(tr):
    """Records grouped per token (seq, pos), in execution (visit) order."""
    tokens = defaultdict(list)
    for r in tr.records:
        tokens[(r.seq, r.pos)].append(r)
    return tokens


def visit_order(tr):
    """(layer, pass) of each visit in plan order."""
    h = tr.h
    s, e = h["loop_start"], h["loop_end"]
    if s is None:
        return [(l, 0) for l in range(h["layers"])]
    order = [(l, 0) for l in range(e)]
    for p in range(1, h["passes"]):
        order += [(l, p) for l in range(s, e)]
    order += [(l, 0) for l in range(e, h["layers"])]
    return order


def streams(tr):
    """Per (layer, pass): per sequence, the list of (pos, rec) sorted by pos."""
    out = defaultdict(lambda: defaultdict(list))
    for r in tr.records:
        out[(r.layer, r.pss)][r.seq].append(r)
    for v in out.values():
        for lst in v.values():
            lst.sort(key=lambda r: r.pos)
    return out


def q(values, p):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


def mean(values):
    return sum(values) / len(values) if values else float("nan")


# ---------------------------------------------------------------- analyses

def summary(tr, args):
    h = tr.h
    toks = tokens_of(tr)
    seqs = {r.seq for r in tr.records}
    modes = Counter(MODES.get(r.flags >> 1, "?") for r in tr.records)
    decode = sum(1 for r in tr.records if r.rows == 1)
    k = tr.k
    resident = sum(bin(r.resid).count("1") for r in tr.records)
    kept = sum(bin(r.kept).count("1") for r in tr.records)
    print("trace: %d records, %d tokens, %d sequences; top-%d of %d experts, %d layers, %d passes (core %s-%s), route_scale %g"
          % (len(tr.records), len(toks), len(seqs), k, h["experts"], h["layers"], h["passes"], h["loop_start"], h["loop_end"], h["route_scale"]))
    print("modes %s; decode-step records %.1f%%; visits/token %.1f" % (dict(modes), 100 * decode / max(1, len(tr.records)), len(tr.records) / max(1, len(toks))))
    print("routes resident at routing time %.1f%%, kept (own expert ran) %.1f%%" % (100 * resident / max(1, k * len(tr.records)), 100 * kept / max(1, k * len(tr.records))))
    mb = [b / 1e6 for b in h["expert_bytes"]]
    print("expert MB per layer: min %.2f max %.2f, all experts %.0f MB" % (min(mb), max(mb), sum(mb) * h["experts"]))


def concentration(tr, args):
    k = tr.k
    by_rank = [[] for _ in range(k)]
    cum = [[] for _ in range(k)]
    need = {0.8: [], 0.9: [], 0.95: [], 0.99: []}
    ent = []
    per_layer = defaultdict(lambda: [[], []])
    for r in tr.records:
        c = 0.0
        for j, w in enumerate(r.w):
            by_rank[j].append(w)
            c += w
            cum[j].append(c)
        for t in need:
            c, n = 0.0, 0
            for w in r.w:
                c += w
                n += 1
                if c >= t - 1e-9:
                    break
            need[t].append(n)
        ent.append(-sum(w * math.log(w) for w in r.w if w > 0))
        per_layer[r.layer][0].append(r.w[0])
        per_layer[r.layer][1].append(r.w[0] + (r.w[1] if k > 1 else 0))
    print("== weight concentration (normalized top-%d weights, heaviest first)" % k)
    print("rank   mean    p10    p50    p90   | cumulative mass mean  p10")
    for j in range(k):
        print("%4d  %.4f %.4f %.4f %.4f  |  %.4f  %.4f" % (j + 1, mean(by_rank[j]), q(by_rank[j], .1), q(by_rank[j], .5), q(by_rank[j], .9), mean(cum[j]), q(cum[j], .1)))
    for t, v in need.items():
        hist = Counter(v)
        print("experts needed for %.0f%% of a token's mass: mean %.2f, distribution %s" % (100 * t, mean(v), dict(sorted(hist.items()))))
    print("routing entropy: mean %.3f nats (uniform over %d: %.3f)" % (mean(ent), k, math.log(k)))
    print("per layer mean top-1 / top-2 mass:")
    print("  " + "  ".join("L%d %.2f/%.2f" % (l, mean(v[0]), mean(v[1])) for l, v in sorted(per_layer.items())))


def locality(tr, args):
    h, k = tr.h, tr.k
    st = streams(tr)
    print("== temporal locality (consecutive tokens of a sequence, same layer and pass)")
    print("P(e at t+1 | e at t): random baseline %.3f" % (k / h["experts"]))
    rows = []
    for (layer, pss), seqs in sorted(st.items()):
        same, wsame, n = 0.0, 0.0, 0
        for lst in seqs.values():
            for a, b in zip(lst, lst[1:]):
                if b.pos != a.pos + 1:
                    continue
                sa = set(a.ids)
                same += sum(1 for e in b.ids if e in sa) / k
                wsame += sum(w for e, w in zip(b.ids, b.w) if e in sa)
                n += 1
        if n:
            rows.append((layer, pss, same / n, wsame / n))
    for layer, pss, p, wp in rows:
        print("  L%-2d pass %d: P %.3f, mass of t+1 on experts of t %.3f" % (layer, pss, p, wp))
    print("  mean over visits: P %.3f, mass %.3f" % (mean([r[2] for r in rows]), mean([r[3] for r in rows])))

    # Reuse distance per layer bank (any pass counts as a use at that token).
    bins = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    hist = Counter()
    total = 0
    bank_uses = defaultdict(lambda: defaultdict(dict))  # layer -> seq -> {pos -> set}
    for r in tr.records:
        bank_uses[r.layer][r.seq].setdefault(r.pos, set()).update(r.ids)
    for layer, seqs in bank_uses.items():
        for seq, by_pos in seqs.items():
            last = {}
            for pos in sorted(by_pos):
                for e in by_pos[pos]:
                    total += 1
                    if e in last:
                        d = pos - last[e]
                        hist[next((b for b in bins if d <= b), "more")] += 1
                    else:
                        hist["first"] += 1
                    last[e] = pos
    print("reuse distance (tokens since the bank last used the expert), share of uses:")
    acc = 0.0
    for b in bins + ["more", "first"]:
        share = hist[b] / max(1, total)
        if b != "first":
            acc += share
        print("  <=%-5s %.3f  cumulative %.3f" % (b, share, acc) if b not in ("more", "first") else "  %-7s %.3f" % (b, share))

    # Working sets over windows.
    print("working set: distinct experts per layer bank in windows of W tokens (non-overlapping)")
    for W in (16, 64, 256):
        sizes = defaultdict(list)
        for layer, seqs in bank_uses.items():
            for seq, by_pos in seqs.items():
                ps = sorted(by_pos)
                if not ps:
                    continue
                start = ps[0]
                while start <= ps[-1]:
                    s = set()
                    for pos in ps[bisect.bisect_left(ps, start):bisect.bisect_left(ps, start + W)]:
                        s |= by_pos[pos]
                    if s:
                        sizes[layer].append(len(s))
                    start += W
        if not sizes:
            continue
        mb = sum(mean(v) * h["expert_bytes"][l] for l, v in sizes.items()) / 1e6
        print("  W=%-4d mean %5.1f experts/layer (max layer %5.1f); whole model %.0f MB to hold a window's experts"
              % (W, mean([mean(v) for v in sizes.values()]), max(mean(v) for v in sizes.values()), mb))


def loop(tr, args):
    h, k = tr.h, tr.k
    if h["loop_start"] is None:
        print("no loop core")
        return
    print("== loop passes: overlap of the chosen sets of one token at the same core layer")
    print("random baseline %.3f; 'mass' = share of the later pass's routing mass on the earlier pass's experts" % (k / h["experts"]))
    toks = tokens_of(tr)
    pairs = [(a, b) for a in range(h["passes"]) for b in range(a + 1, h["passes"])]
    per = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    for recs in toks.values():
        byp = defaultdict(dict)
        for r in recs:
            if h["loop_start"] <= r.layer < h["loop_end"]:
                byp[r.layer][r.pss] = r
        for layer, ps in byp.items():
            for a, b in pairs:
                if a in ps and b in ps:
                    sa = set(ps[a].ids)
                    c = per[layer][(a, b)]
                    c[0] += sum(1 for e in ps[b].ids if e in sa) / k
                    c[1] += sum(w for e, w in zip(ps[b].ids, ps[b].w) if e in sa)
                    c[2] += 1
    allp = defaultdict(list)
    for layer in sorted(per):
        cells = []
        for pr in pairs:
            c = per[layer][pr]
            if c[2]:
                cells.append("p%d-p%d %.2f (mass %.2f)" % (pr[0], pr[1], c[0] / c[2], c[1] / c[2]))
                allp[pr].append((c[0] / c[2], c[1] / c[2]))
        print("  L%-2d %s" % (layer, "  ".join(cells)))
    for pr, v in allp.items():
        print("  mean p%d-p%d: overlap %.3f, mass %.3f" % (pr[0], pr[1], mean([x[0] for x in v]), mean([x[1] for x in v])))


def crosslayer(tr, args):
    h, k, E = tr.h, tr.k, tr.h["experts"]
    toks = tokens_of(tr)
    keys = sorted(toks)
    split = len(keys) // 2
    train, test = keys[:split], keys[split:]
    nvis = max((len(v) for v in toks.values()), default=0)
    # co[v][a][b]: count of a at visit v and b at visit v+1 (training half).
    co = [defaultdict(Counter) for _ in range(nvis)]
    occ = [Counter() for _ in range(nvis + 1)]
    for key in train:
        recs = toks[key]
        for v in range(len(recs)):
            occ[v].update(recs[v].ids)
            if v + 1 < len(recs):
                for a in recs[v].ids:
                    co[v][a].update(recs[v + 1].ids)
    print("== cross-layer: does visit v's choice predict visit v+1's? (train first half of tokens, test second)")
    print("lift = P(b at v+1 | a at v) / P(b at v+1); recall@N = share of v+1's experts (and mass) in the predicted top-N")
    Ns = (8, 16, 32)
    tot = {N: [0.0, 0.0, 0.0, 0.0, 0] for N in Ns}
    lifts = []
    for v in range(nvis - 1):
        n = sum(occ[v + 1].values()) / k or 1
        pb = {b: c / n for b, c in occ[v + 1].items()}
        for a, row in co[v].items():
            na = occ[v][a]
            if na >= 20:
                best = max(row.items(), key=lambda it: it[1] / na / max(pb.get(it[0], 1e-9), 1e-9))
                lifts.append(best[1] / na / max(pb.get(best[0], 1e-9), 1e-9))
        freq_rank = [b for b, _ in occ[v + 1].most_common()]
        for key in test:
            recs = toks[key]
            if v + 1 >= len(recs):
                continue
            score = Counter()
            for a in recs[v].ids:
                na = occ[v][a]
                if na:
                    for b, c in co[v][a].items():
                        score[b] += c / na
            pred = [b for b, _ in score.most_common()]
            truth = dict(zip(recs[v + 1].ids, recs[v + 1].w))
            for N in Ns:
                sp, sf = set(pred[:N]), set(freq_rank[:N])
                t = tot[N]
                t[0] += sum(1 for b in truth if b in sp) / k
                t[1] += sum(w for b, w in truth.items() if b in sp)
                t[2] += sum(1 for b in truth if b in sf) / k
                t[3] += sum(w for b, w in truth.items() if b in sf)
                t[4] += 1
    if lifts:
        print("best-partner lift per expert (experts seen >= 20 times): median %.1f, p90 %.1f" % (q(lifts, .5), q(lifts, .9)))
    for N in Ns:
        t = tot[N]
        if t[4]:
            print("  recall@%-2d co-occurrence %.3f (mass %.3f) vs frequency baseline %.3f (mass %.3f); random %.3f"
                  % (N, t[0] / t[4], t[1] / t[4], t[2] / t[4], t[3] / t[4], min(1.0, N / E)))


def layer_mass(records, layers, experts):
    mass = [[0.0] * experts for _ in range(layers)]
    for r in records:
        m = mass[r.layer]
        for e, w in zip(r.ids, r.w):
            m[e] += w
    return mass


def gini(xs):
    s = sorted(xs)
    n, tot = len(s), sum(s)
    if tot == 0:
        return 0.0
    cum = sum((i + 1) * x for i, x in enumerate(s))
    return (2 * cum) / (n * tot) - (n + 1) / n


def skew(tr, args):
    h = tr.h
    E, L = h["experts"], h["layers"]
    mass = layer_mass(tr.records, L, E)
    print("== per-layer skew: share of the layer's routing mass on its top-N experts (all passes)")
    print("layer  top8  top16  top32  top64  gini  experts for 80/90/95%")
    for l in range(L):
        s = sorted(mass[l], reverse=True)
        tot = sum(s) or 1
        cum, need = 0.0, {}
        for i, x in enumerate(s):
            cum += x
            for t in (0.8, 0.9, 0.95):
                if t not in need and cum >= t * tot:
                    need[t] = i + 1
        print("  L%-2d  %.3f  %.3f  %.3f  %.3f  %.3f  %s" % (l, sum(s[:8]) / tot, sum(s[:16]) / tot, sum(s[:32]) / tot, sum(s[:64]) / tot,
                                                         gini(mass[l]), "/".join(str(need.get(t, "-")) for t in (0.8, 0.9, 0.95))))
    seqs = sorted({r.seq for r in tr.records})
    if len(seqs) >= 2:
        groups = [set(seqs[::2]), set(seqs[1::2])]
        how = "even vs odd sequences (%d / %d)" % (len(groups[0]), len(groups[1]))
    else:
        toks = sorted({(r.seq, r.pos) for r in tr.records})
        half = set(toks[: len(toks) // 2])
        groups = None
        how = "first vs second half of the tokens"
    if groups:
        a = layer_mass([r for r in tr.records if r.seq in groups[0]], L, E)
        b = layer_mass([r for r in tr.records if r.seq in groups[1]], L, E)
    else:
        a = layer_mass([r for r in tr.records if (r.seq, r.pos) in half], L, E)
        b = layer_mass([r for r in tr.records if (r.seq, r.pos) not in half], L, E)
    print("hot-set stability, %s: Jaccard of the top-N sets, and share of B's mass on A's top-N" % how)
    for N in (16, 32, 64):
        jac, cov = [], []
        for l in range(L):
            ta = set(sorted(range(E), key=lambda e: -a[l][e])[:N])
            tb = set(sorted(range(E), key=lambda e: -b[l][e])[:N])
            jac.append(len(ta & tb) / len(ta | tb))
            tot = sum(b[l]) or 1
            cov.append(sum(b[l][e] for e in ta) / tot)
        own = mean([sum(sorted(b[l], reverse=True)[:N]) / (sum(b[l]) or 1) for l in range(L)])
        print("  N=%-3d Jaccard %.3f, B mass on A's top-N %.3f (B's own top-N %.3f)" % (N, mean(jac), mean(cov), own))


# ---------------------------------------------------------------- simulation

def allocate_slots(per_expert, weights, budget, experts, min_slots):
    """Port of allocateSlots (expert_config.go)."""
    n = len(per_expert)

    def total(s):
        return sum(v * per_expert[i] for i, v in enumerate(s))

    if total([experts] * n) <= budget:
        return [experts] * n
    if total([min_slots] * n) > budget:
        raise SystemExit("budget %.0f MB is below the minimum of %d experts per layer" % (budget / 1e6, min_slots))

    def at(k):
        return [min(experts, max(min_slots, int(math.floor(k * weights[i])))) for i in range(n)]

    lo, hi = 0.0, 1.0
    while total(at(hi)) <= budget and hi < 1e12:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if total(at(mid)) <= budget:
            lo = mid
        else:
            hi = mid
    slots = at(lo)
    while True:
        used = total(slots)
        best, gap = -1, -math.inf
        for i in range(n):
            if slots[i] >= experts or used + per_expert[i] > budget:
                continue
            g = lo * weights[i] - slots[i]
            if g > gap:
                best, gap = i, g
        if best < 0:
            return slots
        slots[best] += 1


def slot_order(plan_layer, experts, slots, ranking=None):
    """Port of slotOrder: pinned, warm, then ranking (default: ids)."""
    seen, order, pinned = set(), [], 0
    if plan_layer:
        limit = slots - 1 if slots < experts else slots
        for e in plan_layer.get("pinned", []):
            if 0 <= e < experts and e not in seen and len(order) < limit:
                seen.add(e)
                order.append(e)
        pinned = len(order)
        for e in plan_layer.get("warm", []):
            if 0 <= e < experts and e not in seen and len(order) < slots:
                seen.add(e)
                order.append(e)
    for e in (ranking if ranking is not None else range(experts)):
        if len(order) == slots:
            break
        if e not in seen:
            seen.add(e)
            order.append(e)
    return order, pinned


def parse_policy(spec):
    p = spec.split(":")
    if p[0] in ("exact", "drop"):
        return {"rule": p[0], "tau": 0.0, "name": p[0]}
    if p[0] in ("weight", "mass", "rank") and len(p) == 2:
        return {"rule": p[0], "tau": float(p[1]), "name": spec}
    raise SystemExit("policy %r: want exact, drop, weight:<tau>, mass:<tau> or rank:<r>" % spec)


def decide(pol, w, res):
    """Mirror of thresholdPolicy.fetch; returns fetch flags per route."""
    k = len(w)
    rule, tau = pol["rule"], pol["tau"]
    if rule == "exact":
        return [not r for r in res]
    if rule == "drop":
        return [False] * k
    if rule == "weight":
        return [(not res[j]) and (tau <= 0 or (tau < 1 and w[j] >= tau)) for j in range(k)]
    if rule == "mass":
        out = [False] * k
        if tau >= 1:
            return out
        kept = sum(w[j] for j in range(k) if res[j])
        for j in sorted((j for j in range(k) if not res[j]), key=lambda j: -w[j]):
            if tau > 0 and kept >= 1 - tau:
                break
            out[j] = True
            kept += w[j]
        return out
    # rank: records are heaviest first, so rank = index.
    return [(not res[j]) and j < tau for j in range(k)]


class Bank:
    def __init__(self, order, pinned, slots, refill, decay):
        self.slot_of = {e: i for i, e in enumerate(order)}
        self.expert = list(order) + [None] * (slots - len(order))
        self.pinned = [i < pinned for i in range(slots)]
        self.last = [0] * slots
        self.refill, self.decay = refill, decay
        self.freq = defaultdict(float)
        self.ftime = defaultdict(int)

    def score(self, e, now):
        return self.freq[e] * self.decay ** (now - self.ftime[e])

    def touch(self, e, now):
        self.freq[e] = self.score(e, now) + 1
        self.ftime[e] = now
        s = self.slot_of.get(e)
        if s is not None:
            self.last[s] = now

    def install(self, missing, need, now):
        """Install missing experts (all fetched); returns nothing. Evicts LRU or LFU unpinned slots outside need."""
        if self.refill == "static":
            return
        victims = [s for s, e in enumerate(self.expert) if not self.pinned[s] and (e is None or e not in need)]
        if self.refill == "opt":
            # Belady: evict the expert needed furthest in the future (an upper
            # bound for any eviction policy; needs self.future).
            def next_use(sl):
                e = self.expert[sl]
                if e is None:
                    return -1
                ts = self.future.get(e, ())
                i = bisect.bisect_right(ts, now)
                return ts[i] if i < len(ts) else float("inf")
            victims.sort(key=lambda sl: -next_use(sl) if next_use(sl) != -1 else float("-inf"))
        elif self.refill == "lfu":
            victims.sort(key=lambda s: (self.expert[s] is not None, self.score(self.expert[s], now) if self.expert[s] is not None else -1, self.last[s]))
        else:
            victims.sort(key=lambda s: (self.expert[s] is not None, self.last[s]))
        # More missing than victims: the runner runs the visit in segments; the
        # last ones stay resident.
        for e, s in zip(missing[-len(victims):] if len(missing) > len(victims) else missing, victims):
            old = self.expert[s]
            if old is not None:
                del self.slot_of[old]
            self.expert[s] = e
            self.slot_of[e] = s
            self.last[s] = now


def simulate_one(tr, pol, refill, slots, orders, args):
    h, k = tr.h, tr.k
    banks = [Bank(orders[l][0], orders[l][1], slots[l], refill, args.lfu_decay) for l in range(h["layers"])]
    eb = h["expert_bytes"]
    st = {"tokens": 0, "decode_tokens": 0, "routes": 0, "hits": 0, "fetch": 0, "fetch_bytes": 0, "dropped": 0, "dmass": 0.0,
          "dec_fetch": 0, "dec_dropped": 0, "dec_dmass": 0.0, "dec_bytes": 0, "visits": 0}
    # Group records per (forward, layer, pass) in file order.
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
    if refill == "opt":
        future = [defaultdict(list) for _ in range(h["layers"])]
        for t, g in enumerate(groups, start=1):
            for r in g:
                for e in r.ids:
                    lst = future[g[0].layer][e]
                    if not lst or lst[-1] != t:
                        lst.append(t)
        for l, bank in enumerate(banks):
            bank.future = future[l]
    seen_tokens = set()
    now = 0
    for g in groups:
        now += 1
        b = banks[g[0].layer]
        need, decode = set(), g[0].rows == 1
        fetched_routes = []
        for r in g:
            if (r.seq, r.pos, r.fwd) not in seen_tokens:
                seen_tokens.add((r.seq, r.pos, r.fwd))
                st["tokens"] += 1
                st["decode_tokens"] += decode
            res = [e in b.slot_of for e in r.ids]
            f = decide(pol, r.w, res)
            st["routes"] += k
            st["hits"] += sum(res)
            st["visits"] += 1
            for j, e in enumerate(r.ids):
                if res[j] or f[j]:
                    need.add(e)
                else:
                    st["dropped"] += 1
                    st["dmass"] += r.w[j]
                    if decode:
                        st["dec_dropped"] += 1
                        st["dec_dmass"] += r.w[j]
        missing = sorted(e for e in need if e not in b.slot_of)
        nb = len(missing) * eb[g[0].layer]
        st["fetch"] += len(missing)
        st["fetch_bytes"] += nb
        if decode:
            st["dec_fetch"] += len(missing)
            st["dec_bytes"] += nb
        b.install(missing, need, now)
        for e in need:
            b.touch(e, now)
    return st


def resident_orders(tr, args, slots, plan, ranking_src):
    h = tr.h
    rankings = None
    if ranking_src is not None:
        mass = layer_mass(ranking_src.records, h["layers"], h["experts"])
        rankings = [sorted(range(h["experts"]), key=lambda e: -mass[l][e]) for l in range(h["layers"])]
    orders = []
    for l in range(h["layers"]):
        pl = None
        if plan:
            pl = next((x for x in plan.get("layers", []) if x.get("layer") == l), None)
        orders.append(slot_order(pl, h["experts"], slots[l], rankings[l] if rankings else None))
    return orders


def layer_weights(tr, plan):
    h = tr.h
    w = [0.0] * h["layers"]
    for (l, _) in visit_order(tr):
        w[l] += 1
    if plan:
        for x in plan.get("layers", []):
            if x.get("slots", 0) > 0:
                w[x["layer"]] = float(x["slots"])
    return w


def simulate(tr, args):
    h = tr.h
    plan = json.load(open(args.plan)) if args.plan else None
    calib = read_traces(args.calib, args.mode) if args.calib else tr
    budgets = [float(b) for b in args.budget_mb.split(",")] if args.budget_mb else [None]
    policies = [parse_policy(s) for s in args.policies.split(",")]
    refills = args.refill.split(",")
    inits = args.init.split(",")
    rows = []
    print("== what-if replay of %d records (%s routing; assumes routing does not change under the policy)" % (len(tr.records), h["mode"]))
    if args.calib is None and "mass" in inits:
        print("note: --init mass ranks experts on the replayed trace itself (in-sample); pass --calib for a held-out ranking")
    print("%-8s %-6s %-5s %-14s %7s %8s %8s %9s %9s %9s %8s" % ("budget", "init", "refill", "policy", "hit", "fetch/t", "MB/t", "drop/t", "dmass/t", "dmass/vis", "est_ms"))
    for budget in budgets:
        if args.slots:
            slots = [min(h["experts"], args.slots)] * h["layers"]
        else:
            bud = budget if budget is not None else (plan or {}).get("budget_mb")
            if bud is None:
                raise SystemExit("give --budget-mb, --slots or a plan with budget_mb")
            slots = allocate_slots(h["expert_bytes"], layer_weights(tr, plan), int(bud * 1e6), h["experts"], h["top_k"])
        for init in inits:
            orders = resident_orders(tr, args, slots, plan, calib if init == "mass" else None)
            for refill in refills:
                for pol in policies:
                    st = simulate_one(tr, pol, refill, slots, orders, args)
                    dt = max(1, st["decode_tokens"])
                    use_dec = st["decode_tokens"] > 0
                    n = dt if use_dec else max(1, st["tokens"])
                    fetch = (st["dec_fetch"] if use_dec else st["fetch"]) / n
                    mbt = (st["dec_bytes"] if use_dec else st["fetch_bytes"]) / n / 1e6
                    drop = (st["dec_dropped"] if use_dec else st["dropped"]) / n
                    dmass = (st["dec_dmass"] if use_dec else st["dmass"]) / n
                    vis = st["visits"] / max(1, st["tokens"])
                    syncs = 0 if pol["rule"] == "drop" else sum(1 for l, _ in visit_order(tr) if slots[l] < h["experts"])
                    est = args.ms_base + args.ms_sync * syncs + args.ms_read * fetch
                    row = {"budget_mb": budget, "slots": sum(slots), "init": init, "refill": refill, "policy": pol["name"],
                           "hit_rate": st["hits"] / max(1, st["routes"]), "fetched_per_token": fetch, "read_mb_per_token": mbt,
                           "dropped_per_token": drop, "dropped_mass_per_token": dmass, "dropped_mass_per_visit": dmass / max(1e-9, vis),
                           "est_ms_per_token": est, "decode_tokens": st["decode_tokens"], "tokens": st["tokens"]}
                    rows.append(row)
                    print("%-8s %-6s %-5s %-14s %7.3f %8.1f %8.1f %9.2f %9.3f %9.4f %8.0f" % (
                        "%g" % budget if budget else "plan", init, refill, pol["name"], row["hit_rate"], fetch, mbt, drop, dmass,
                        row["dropped_mass_per_visit"], est))
    print("per-token numbers are over decode steps (single-token forwards) when the trace has them.")
    print("est_ms = %.0f + %.2f x synced visits + %.2f x fetched experts: a rough model from INKLING.md numbers; calibrate with inkling-kld." % (args.ms_base, args.ms_sync, args.ms_read))
    if args.json:
        with open(args.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def make_plan(tr, args):
    """Greedy: give slots to the layer whose next expert adds the most routing
    mass per byte, warm = experts by mass, pinned = the top pin_frac."""
    h = tr.h
    E, L = h["experts"], h["layers"]
    mass = layer_mass(tr.records, L, E)
    tot = sum(sum(m) for m in mass) or 1
    ranked = [sorted(range(E), key=lambda e: -mass[l][e]) for l in range(L)]
    eb = h["expert_bytes"]
    budget = int(args.budget_mb * 1e6)
    slots = [h["top_k"]] * L
    used = sum(slots[l] * eb[l] for l in range(L))
    if used > budget:
        raise SystemExit("budget below the top-k minimum")
    import heapq
    heap = [(-mass[l][ranked[l][slots[l]]] / eb[l], l) for l in range(L) if slots[l] < E]
    heapq.heapify(heap)
    while heap:
        _, l = heapq.heappop(heap)
        if used + eb[l] > budget:
            continue
        slots[l] += 1
        used += eb[l]
        if slots[l] < E:
            heapq.heappush(heap, (-mass[l][ranked[l][slots[l]]] / eb[l], l))
    layers = []
    covered = 0.0
    for l in range(L):
        s = slots[l]
        npin = min(int(args.pin_frac * s), s - 1 if s < E else s)
        layers.append({"layer": l, "slots": s, "pinned": ranked[l][:npin], "warm": ranked[l][npin:s]})
        covered += sum(mass[l][e] for e in ranked[l][:s])
    plan = {"version": 1, "experts": E, "budget_mb": args.budget_mb, "layers": layers}
    with open(args.out, "w") as f:
        json.dump(plan, f, indent=1)
    print("wrote %s: %d slots, %.0f MB, static resident mass %.3f of the trace (in-sample)" % (args.out, sum(slots), used / 1e6, covered / tot))
    print("slots per layer: %s" % slots)


def write_cooc(tr, args):
    """Counts for the runner's co-occurrence prefetch predictor, the same pairs
    the runner counts online: for each token row, visit v's chosen experts
    against visit v+d's (records grouped per token in plan order)."""
    h, k, E = tr.h, tr.k, tr.h["experts"]
    order = visit_order(tr)
    index = {vp: i for i, vp in enumerate(order)}
    depth = args.depth
    occ = defaultdict(lambda: [0] * E)
    pairs = defaultdict(Counter)
    tokens = 0
    for recs in tokens_of(tr).values():
        vis = {}
        for r in recs:
            v = index.get((r.layer, r.pss))
            if v is None:
                raise SystemExit("record of layer %d pass %d is not in the plan" % (r.layer, r.pss))
            vis[v] = r.ids
        tokens += 1
        for v, ids in vis.items():
            for d in range(1, depth + 1):
                nxt = vis.get(v + d)
                if nxt is None:
                    continue
                o, c = occ[(v, d)], pairs[(v, d)]
                for a in ids:
                    o[a] += 1
                    for b in nxt:
                        c[(a, b)] += 1
    visits = []
    for (v, d) in sorted(occ):
        layer, pss = order[v]
        visits.append({"visit": v, "layer": layer, "pass": pss, "d": d, "occ": occ[(v, d)],
                       "pairs": [[a, b, n] for (a, b), n in sorted(pairs[(v, d)].items())]})
    out = {"version": 1, "experts": E, "top_k": k, "depth": depth, "tokens": tokens, "visits": visits}
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote %s: %d tokens, %d (visit, distance) tables, depth %d" % (args.out, tokens, len(visits), depth))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["summary", "concentration", "locality", "loop", "crosslayer", "skew", "all", "simulate", "plan", "cooc"])
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--mode", choices=sorted(MODES.values()), help="keep only records routed in this mode (a trace may hold several policy runs)")
    ap.add_argument("--budget-mb", help="simulate: comma list of budgets; plan: one budget")
    ap.add_argument("--slots", type=int, help="simulate: uniform slots per layer instead of a budget")
    ap.add_argument("--plan", help="simulate: plan.json for slots weights, pinned and warm experts")
    ap.add_argument("--init", default="ids", help="simulate: resident order after pinned/warm: ids (the runner's default), mass (hot set by routing mass); comma list")
    ap.add_argument("--calib", nargs="*", help="simulate: traces to rank experts for --init mass (default: the replayed trace)")
    ap.add_argument("--policies", default="exact,drop,weight:0.02,weight:0.05,weight:0.1,mass:0.05,mass:0.1,mass:0.2,rank:1,rank:2,rank:4")
    ap.add_argument("--refill", default="lru", help="simulate: lru (the runner), lfu (decayed counts), opt (Belady upper bound), static (fetched experts are not kept); comma list")
    ap.add_argument("--lfu-decay", type=float, default=0.98, help="simulate: LFU decay per visit of the layer")
    ap.add_argument("--ms-base", type=float, default=52.0, help="simulate: ms per token with no reads and no syncs")
    ap.add_argument("--ms-sync", type=float, default=0.6, help="simulate: ms per synchronized visit")
    ap.add_argument("--ms-read", type=float, default=0.53, help="simulate: ms per fetched expert (4 readers)")
    ap.add_argument("--json", help="simulate: append result rows as JSON lines")
    ap.add_argument("--out", help="plan: output file (default plan.json); cooc: output file (default cooc.json)")
    ap.add_argument("--depth", type=int, default=1, help="cooc: visits ahead counted")
    ap.add_argument("--pin-frac", type=float, default=0.5, help="plan: share of each layer's slots pinned")
    args = ap.parse_args()
    if args.command == "plan" and args.budget_mb:
        args.budget_mb = float(args.budget_mb)
    if args.out is None:
        args.out = "cooc.json" if args.command == "cooc" else "plan.json"
    tr = read_traces(args.traces, args.mode)
    if not tr.records:
        raise SystemExit("no records (check --mode)")
    if args.command == "all":
        for fn in (summary, concentration, locality, loop, crosslayer, skew):
            fn(tr, args)
            print()
    elif args.command == "cooc":
        write_cooc(tr, args)
    elif args.command == "plan":
        if not args.budget_mb:
            raise SystemExit("plan needs --budget-mb")
        make_plan(tr, args)
    else:
        {"summary": summary, "concentration": concentration, "locality": locality, "loop": loop,
         "crosslayer": crosslayer, "skew": skew, "simulate": simulate}[args.command](tr, args)


if __name__ == "__main__":
    main()
