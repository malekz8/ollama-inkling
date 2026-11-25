#!/usr/bin/env python3
"""Loop attribution: synthetic weight-space programming tasks with checkers,
run with thinking on through a fork server, to compare server settings
(e.g. OLLAMA_INKLING_THINK_BIAS -2 vs 0). Synthetic prompts only.

  python3 -I runs/loop_attrib.py --port 11502 --label bias-2 --out runs/loop-attrib/bias-2.jsonl

Per task: thinking tokens, answer correctness (the weights are evaluated
here, no model code runs), and a repetition score of the thinking (share of
repeated 8-word shingles), the "loop" signal.
"""
import argparse
import itertools
import json
import os
import re
import time
import urllib.request

FORMAT = ("Think it through, then give ONLY the final answer as one JSON object in a ```json block, "
          "with plain numbers (no expressions).")


def step(x):
    return 1.0 if x > 0 else 0.0


def relu(x):
    return max(0.0, x)


def check_xor(a):
    W1, b1, w2, b2 = a["W1"], a["b1"], a["w2"], a["b2"]
    for x in itertools.product([0, 1], repeat=2):
        h = [step(W1[i][0] * x[0] + W1[i][1] * x[1] + b1[i]) for i in range(2)]
        if step(w2[0] * h[0] + w2[1] * h[1] + b2) != float(x[0] ^ x[1]):
            return False
    return True


def check_majority(a):
    w, b = a["w"], a["b"]
    return all(step(sum(wi * xi for wi, xi in zip(w, x)) + b) == float(sum(x) >= 2)
               for x in itertools.product([0, 1], repeat=3))


def check_parity(a):
    W1, b1, w2, b2 = a["W1"], a["b1"], a["w2"], a["b2"]
    if len(W1) > 3:
        return False
    for x in itertools.product([0, 1], repeat=3):
        h = [step(sum(W1[i][j] * x[j] for j in range(3)) + b1[i]) for i in range(len(W1))]
        if step(sum(w2[i] * h[i] for i in range(len(h))) + b2) != float(sum(x) % 2):
            return False
    return True


def check_half_adder(a):
    for x in itertools.product([0, 1], repeat=2):
        s = step(sum(wi * xi for wi, xi in zip(a["carry_w"], x)) + a["carry_b"])
        if s != float(x[0] & x[1]):
            return False
        h = [step(a["sum_W1"][i][0] * x[0] + a["sum_W1"][i][1] * x[1] + a["sum_b1"][i]) for i in range(2)]
        if step(a["sum_w2"][0] * h[0] + a["sum_w2"][1] * h[1] + a["sum_b2"]) != float(x[0] ^ x[1]):
            return False
    return True


def check_abs(a):
    w1, w2 = a["w1"], a["w2"]
    for x in [-3.0, -1.5, -0.2, 0.0, 0.7, 2.0, 5.0]:
        y = sum(w2[i] * relu(w1[i] * x) for i in range(len(w1)))
        if abs(y - abs(x)) > 1e-6:
            return False
    return len(w1) <= 2


def check_max(a):
    W1, b1, w2, b2 = a["W1"], a["b1"], a["w2"], a["b2"]
    for x, y in [(0, 0), (1, 2), (3, -1), (-2, -5), (0.5, 0.25), (-1, 4), (7, 7)]:
        h = [relu(W1[i][0] * x + W1[i][1] * y + b1[i]) for i in range(len(W1))]
        out = sum(w2[i] * h[i] for i in range(len(h))) + b2
        if abs(out - max(x, y)) > 1e-6:
            return False
    return len(W1) <= 4


TASKS = [
    ("xor", "Design a 2-2-1 neural network with step activations (step(z) = 1 if z > 0 else 0) on both layers that computes XOR "
            "of two binary inputs. JSON keys: W1 (2x2, row i = hidden unit i), b1 (2), w2 (2), b2 (number).", check_xor),
    ("majority", "Give weights for a single threshold unit (output = 1 if w.x + b > 0 else 0) that outputs 1 exactly when at least "
                 "two of three binary inputs are 1. JSON keys: w (3), b.", check_majority),
    ("parity3", "Design a network with at most 3 hidden step units (step(z) = 1 if z > 0 else 0) and one step output unit that "
                "computes the parity (XOR) of three binary inputs. JSON keys: W1 (list of rows of 3), b1, w2, b2.", check_parity),
    ("half_adder", "Build a half adder from step units (step(z) = 1 if z > 0 else 0). Carry: one unit with weights carry_w (2) and "
                   "bias carry_b. Sum: a 2-2-1 step network with sum_W1 (2x2), sum_b1 (2), sum_w2 (2), sum_b2.", check_half_adder),
    ("abs", "Write |x| for real x exactly as y = sum_i w2[i] * relu(w1[i] * x) with at most two hidden ReLU units and no biases. "
            "JSON keys: w1, w2.", check_abs),
    ("max", "Write max(x, y) for real x, y exactly as a one-hidden-layer ReLU network with at most 4 hidden units: "
            "out = sum_i w2[i] * relu(W1[i][0]*x + W1[i][1]*y + b1[i]) + b2. JSON keys: W1, b1, w2, b2.", check_max),
]


def chat(port, model, prompt, num_predict, seed):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt + "\n\n" + FORMAT}], "stream": False,
                       "think": True, "options": {"num_predict": num_predict, "seed": seed}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", body, {"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.load(r)
    m = out.get("message", {})
    return m.get("thinking") or "", m.get("content") or "", out.get("eval_count", 0), time.time() - start, out


def repetition(text, n=8):
    words = text.split()
    shingles = [" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
    if not shingles:
        return 0.0
    return 1 - len(set(shingles)) / len(shingles)


def parse(content):
    m = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S) or re.findall(r"(\{.*\})", content, re.S)
    for cand in reversed(m):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="inkling2-mini:oq4e-mtp")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-predict", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["task"] for l in open(a.out)}
    with open(a.out, "a") as f:
        for name, prompt, check in TASKS:
            if name in done:
                continue
            thinking, content, ntok, secs, raw = chat(a.port, a.model, prompt, a.num_predict, a.seed)
            ans = parse(content)
            try:
                ok = bool(ans) and check(ans)
            except Exception as e:  # malformed answer
                ok = False
            row = {"label": a.label, "task": name, "ok": ok, "tokens": ntok, "seconds": round(secs, 1),
                   "tok_s": round(ntok / max(secs, 1e-6), 2), "thinking_words": len(thinking.split()),
                   "repetition": round(repetition(thinking), 4), "capped": ntok >= a.num_predict,
                   "answer": content[-1500:], "thinking_tail": thinking[-1500:]}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{a.label} {name}: {'PASS' if ok else 'fail'} {ntok} tok, rep {row['repetition']:.3f}, {secs:.0f} s", flush=True)


if __name__ == "__main__":
    main()
