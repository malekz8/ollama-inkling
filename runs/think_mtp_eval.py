"""Real-weights check of the thinking-only penalties and MTP drafting through a running fork server.

    python3 -I runs/think_mtp_eval.py --port 11502 --model inkling2-mini:oq25e --label bias-on --out runs/think-mtp.jsonl

Greedy decoding (temperature 0, fixed seed). For each prompt it records the thinking text's
length and marker counts, the answer, and decode speed. Prompts are synthetic, written here.
"""
import argparse
import json
import re
import time
import urllib.request

PROMPTS = {
    "trains": "A train leaves city A at 2:00 pm going 60 mph toward city B, 210 miles away. A second train "
              "leaves B at 2:30 pm going 80 mph toward A. At what time do they meet? Give the time only.",
    "boxes": "Three boxes are labeled 'apples', 'oranges' and 'mixed', and every label is wrong. You may take "
             "one fruit from one box without looking inside. Which box do you pick from, and how do you then "
             "relabel all three? Answer in two sentences.",
    "code": "Write a Python function is_balanced(s) that returns True when the brackets ()[]{} in s are "
            "balanced. Code only, no explanation.",
}

# The paper's markers plus line-start hesitation words, matched as whole words.
MARKER_WORDS = ["perhaps", "maybe", "wait", "actually", "hold", "hmm", "hmmm", "alternatively", "however",
                "instead", "but", "though", "although", "yet", "rather", "unless", "otherwise", "nonetheless",
                "nevertheless", "regardless", "still", "anyway", "or", "either", "whether", "uncertain",
                "unsure", "possibly", "might", "could", "another", "different", "reconsider", "rethink",
                "backtrack", "retry", "revisit", "doubt", "confused", "wrong", "mistake", "error", "incorrect"]
MARKER_RE = re.compile(r"\b(" + "|".join(MARKER_WORDS) + r")\b", re.IGNORECASE)


def chat(port, model, prompt, think, num_predict):
    body = {"model": model, "stream": False, "think": think,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 7, "num_predict": num_predict}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    out["_wall"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11502)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--think", default="on,off")
    ap.add_argument("--num-predict", type=int, default=1200)
    a = ap.parse_args()
    with open(a.out, "a") as f:
        for name in a.prompts.split(","):
            for think in a.think.split(","):
                r = chat(a.port, a.model, PROMPTS[name], think == "on", a.num_predict)
                msg = r.get("message", {})
                thinking, answer = msg.get("thinking", "") or "", msg.get("content", "") or ""
                markers = MARKER_RE.findall(thinking)
                rec = {"label": a.label, "model": a.model, "prompt": name, "think": think,
                       "thinking_chars": len(thinking), "thinking_words": len(thinking.split()),
                       "markers": len(markers), "markers_per_100w": round(100 * len(markers) / max(1, len(thinking.split())), 2),
                       "eval_count": r.get("eval_count"), "tok_s": round(r["eval_count"] / (r["eval_duration"] / 1e9), 2) if r.get("eval_duration") else None,
                       "prompt_tok_s": round(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9), 1) if r.get("prompt_eval_duration") else None,
                       "done_reason": r.get("done_reason"), "wall_s": round(r["_wall"], 1),
                       "answer": answer.strip()[:400], "thinking_head": thinking[:200]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{a.label:10} {name:7} think={think:3} tokens={rec['eval_count']} tok/s={rec['tok_s']} "
                      f"think_words={rec['thinking_words']} markers={rec['markers']} done={rec['done_reason']} "
                      f"answer={answer.strip()[:80]!r}", flush=True)


if __name__ == "__main__":
    main()
