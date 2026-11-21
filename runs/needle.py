#!/usr/bin/env python3
"""Needle / multi-fact recall test for Inkling tiered KV (Python stdlib only).

Inserts N synthetic facts ("needles") at given depths of runs/long_text.txt,
then asks for each one at the end. Generation runs through the engine with no
server: `inkling-kld -generate` prefills the context once, then for each
question decodes greedily up to a newline (answers stay in the context, so
question k sees the earlier answers). Every KV setting runs on the same
prompt; recall = the needle's 7-digit code appears in the answer.

Run from the repository root (it uses inkling-kld's RAM gate and memory
watchdog; --dry-run only checks the gate):

    python3 -I runs/needle.py --floors 4,3 --budget-mb 2500
    python3 -I runs/needle.py --self-test          # no model: checks this script

bf16 runs once, then tiered once per floor. At 32K tokens the global layers'
KV is ~1.07 GB in bf16 (8 visits x 32K x 8 heads x 128 x 2 (K, V) x 2 bytes)
and ~0.35 GB tiered (floor 4) / ~0.31 GB (floor 3); the 40 local visits'
1024-token windows add ~0.17 GB either way. Attention scratch (dequantized
history, its float32 copy, the prefill chunk's dense relative bias) is
~0.9 GB more. inkling-kld prints the exact numbers and refuses to load if the
gate fails.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys

NAMES = ["Amber", "Cobalt", "Juniper", "Saffron", "Tundra", "Marigold", "Obsidian", "Willow", "Quartz", "Harbor"]


def make_needles(n, seed):
    r = random.Random(seed)
    names = r.sample(NAMES, n)
    return [{"name": name, "code": "".join(r.choice("123456789") for _ in range(7))} for name in names]


def fact(n):
    return f"Note for the reader: the access code for the {n['name']} vault is {n['code']}. Remember this code."


def question(n):
    return f"\n\nQuestion: What is the access code for the {n['name']} vault?\nAnswer: The access code for the {n['name']} vault is"


def insert(text, needles, depths):
    """Insert each needle as its own paragraph at the paragraph boundary nearest
    to depth * len(text). Returns the text and each needle's char offset."""
    paras = text.split("\n\n")
    starts, pos = [], 0
    for p in paras:
        starts.append(pos)
        pos += len(p) + 2
    order = sorted(range(len(needles)), key=lambda i: depths[i])
    inserted = {}
    for i in order:
        target = depths[i] * len(text)
        at = min(range(len(starts)), key=lambda j: abs(starts[j] - target))
        while at in inserted.values():
            at += 1
        inserted[i] = at
    out, offsets = [], {}
    for j, p in enumerate(paras):
        for i, at in inserted.items():
            if at == j:
                offsets[i] = sum(len(x) + 2 for x in out)
                out.append(fact(needles[i]))
        out.append(p)
    return "\n\n".join(out), [offsets[i] for i in range(len(needles))]


def recalled(needle, answer):
    return needle["code"] in re.sub(r"[\s,]", "", answer)


def build(a):
    with open(a.text, encoding="utf-8") as f:
        text = f.read()
    if a.max_chars:
        text = text[: a.max_chars]
    needles = make_needles(a.n, a.seed)
    depths = [float(x) for x in a.depths.split(",")]
    if len(depths) != a.n:
        sys.exit(f"--depths has {len(depths)} values, want --n {a.n}")
    context, offsets = insert(text, needles, depths)
    segments = [context] + [question(n) for n in needles]
    return needles, depths, offsets, segments


def run_tool(a, seg_path, kv, extra):
    cmd = [a.binary, "-model", a.model, "-generate", seg_path, "-kv", kv, "-out", a.out,
           "-budget-mb", str(a.budget_mb), "-max-new", str(a.max_new)] + extra
    if a.dry_run:
        cmd.append("-dry-run")
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if p.returncode != 0:
        sys.exit(f"inkling-kld exited {p.returncode}")
    return [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]


def report(needles, depths, rows):
    print(f"\n{'kv':44s} " + " ".join(f"{n['name'] + '@' + format(d, '.2f'):>16s}" for n, d in zip(needles, depths)) + "   recall")
    for row in rows:
        hits = [recalled(n, ans["text"]) for n, ans in zip(needles, row["answers"])]
        print(f"{row['kv']:44s} " + " ".join(f"{'ok' if h else 'MISS':>16s}" for h in hits) + f"   {sum(hits)}/{len(hits)}")
        for n, ans, h in zip(needles, row["answers"], hits):
            if not h:
                print(f"    {n['name']}: want {n['code']}, got {ans['text']!r}")
        tiers = ", ".join(f"{'bf16' if t['bits'] == 16 else 'q%d' % t['bits']} {t['mb']:.1f} MB" for t in row.get("kv_tiers") or [])
        print(f"    KV {tiers}; wall {row.get('wall_s', 0):.0f} s, MLX peak {row.get('mlx_peak_mb', 0) / 1e3:.2f} GB")


def self_test():
    text = "\n\n".join(f"paragraph {i} " + "x" * 50 for i in range(200))
    needles = make_needles(5, 1)
    depths = [0.05, 0.25, 0.5, 0.75, 0.95]
    out, offsets = insert(text, needles, depths)
    for n, off, d in zip(needles, offsets, depths):
        assert out[off:].startswith(fact(n)), (n, off)
        assert abs(off / len(out) - d) < 0.03, (off, len(out), d)
    assert out.count("Note for the reader") == 5
    assert recalled(needles[0], f" {needles[0]['code']}.") and not recalled(needles[0], " 1234567")
    assert recalled(needles[1], " " + needles[1]["code"][:3] + " " + needles[1]["code"][3:])
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/long_text.txt")
    ap.add_argument("--max-chars", type=int, default=0, help="truncate the text (0: all) for a shorter test")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--depths", default="0.05,0.25,0.5,0.75,0.95")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--floors", default="4,3", help="tiered floor bits to test after bf16")
    ap.add_argument("--no-bf16", action="store_true", help="skip the bf16 run")
    ap.add_argument("--binary", default="runs/inkling-kld.new")
    ap.add_argument("--model", default="inkling2-mini:oq25e")
    ap.add_argument("--budget-mb", type=float, default=2500)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--out", default="runs/needle")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("tool_args", nargs="*", help="extra inkling-kld flags after --, e.g. -- -kv-recent 128")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return

    os.makedirs(a.out, exist_ok=True)
    needles, depths, offsets, segments = build(a)
    seg_path = os.path.join(a.out, "segments.json")
    with open(seg_path, "w", encoding="utf-8") as f:
        json.dump({"segments": segments, "needles": needles, "depths": depths, "char_offsets": offsets}, f)
    print(f"context {len(segments[0])} chars, {a.n} needles at depths {depths}; prompt in {seg_path}", file=sys.stderr)

    rows = []
    if not a.no_bf16:
        rows += run_tool(a, seg_path, "bf16", a.tool_args)
    for floor in [x for x in a.floors.split(",") if x.strip()]:
        rows += run_tool(a, seg_path, "tiered", ["-kv-floor", floor.strip()] + a.tool_args)
    if a.dry_run:
        return
    report(needles, depths, rows)
    with open(os.path.join(a.out, "recall.jsonl"), "a", encoding="utf-8") as f:
        for row in rows:
            hits = [recalled(n, ans["text"]) for n, ans in zip(needles, row["answers"])]
            f.write(json.dumps({"kv": row["kv"], "recall": hits, "answers": [x["text"] for x in row["answers"]],
                                "needles": needles, "depths": depths, "time": row.get("time")}) + "\n")


if __name__ == "__main__":
    main()
