#!/usr/bin/env python3
"""LoopCD task-accuracy gate: greedy answers from a running fork server on
HumanEval and GSM8K subsets, scored locally.

  python3 -I runs/loopcd_gate.py --port 11502 --label w0 --out runs/loopcd-gate/w0.jsonl

Items are a fixed spread over each set (the same for every setting), so runs
compare pairwise. Code answers run under sandbox-exec with no network and
writes only inside a temporary directory, 10 s per test.
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "tasks-data")

SANDBOX = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))
"""


def spread(items, n):
    if n <= 0:
        return []
    if n >= len(items):
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def chat(port, model, prompt, max_tokens):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": max_tokens, "reasoning_effort": "none", "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    usage = out.get("usage", {})
    return msg.get("content") or "", usage.get("completion_tokens", 0), time.time() - start


def code_block(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    return text


def run_code(program):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        path = os.path.join(tmp, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        profile = SANDBOX.format(tmp=tmp)
        try:
            p = subprocess.run(["sandbox-exec", "-p", profile, sys.executable, "-I", path], cwd=tmp,
                               capture_output=True, timeout=10, text=True)
            return p.returncode == 0, p.stderr[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def number(text):
    m = re.findall(r"[Aa]nswer\s*[:：]\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", text)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-code", type=int, default=30)
    ap.add_argument("--n-math", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=640)
    a = ap.parse_args()
    he = [json.loads(l) for l in gzip.open(os.path.join(DATA, "humaneval/HumanEval.jsonl.gz"), "rt")]
    gs = [json.loads(l) for l in open(os.path.join(DATA, "gsm8k/test.jsonl"))]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    out = open(a.out, "a")
    tasks = [("code", t) for t in spread(he, a.n_code)] + [("math", t) for t in spread(gs, a.n_math)]
    for kind, t in tasks:
        tid = t["task_id"] if kind == "code" else "gsm8k/%d" % gs.index(t)
        if tid in done:
            continue
        if kind == "code":
            prompt = ("Complete this Python function. Reply with the complete function, including the signature and "
                      "any imports it needs, in one ```python code block and no explanation.\n\n```python\n" + t["prompt"] + "```")
        else:
            prompt = ("Solve this problem. Show brief working, then end with a final line of the form "
                      "'Answer: <number>'.\n\n" + t["question"])
        text, ntok, secs = chat(a.port, a.model, prompt, a.max_tokens)
        if kind == "code":
            prog = t["prompt"] + "\n" + code_block(text) + "\n\n" + t["test"] + f"\ncheck({t['entry_point']})\n"
            # The answer repeats the signature; defining it twice is fine in Python.
            ok, err = run_code(prog)
        else:
            gold = float(t["answer"].split("####")[-1].strip().replace(",", ""))
            got = number(text)
            ok, err = got is not None and abs(got - gold) < 1e-6, f"got {got} gold {gold}"
        row = {"label": a.label, "kind": kind, "id": tid, "ok": ok, "tokens": ntok, "seconds": round(secs, 2),
               "tok_s": round(ntok / max(secs, 1e-6), 2), "detail": err if not ok else "", "answer": text}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"{a.label} {tid}: {'PASS' if ok else 'fail'} ({ntok} tok, {secs:.0f} s)", flush=True)
    rows = [json.loads(l) for l in open(a.out)]
    for kind in ("code", "math"):
        rs = [r for r in rows if r["kind"] == kind and (kind != "code" or a.n_code > 0)]
        if rs:
            print(f"{a.label} {kind}: {sum(r['ok'] for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    main()
