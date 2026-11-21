"""Budget/mode sweep for the Inkling SSD expert cache (synthetic prompts only).

Each config: RAM gate -> guarded server -> fixed prompts at temperature 0 -> stats -> stop.
Usage: python3 -I sweep.py <out.jsonl> <budget_mb:mode> ...
"""
import json, os, re, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 11502
FIXED_GB = 1.82 + 0.7          # non-expert weights + KV/scratch at num_ctx 2048
MARGIN_GB = 2.5                # user-approved gate margin
PROMPTS = [
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively. Keep it short.", True, 500),
    ("fact", "Name the three largest planets in the solar system, largest first, in one sentence.", True, 300),
    ("reason", "A shop sells pens at 3 for $2. How much do 12 pens cost? Show the calculation briefly.", True, 300),
]


def reclaimable_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {m.group(1).strip(): int(m.group(2)) for m in re.finditer(r"(.+?):\s+(\d+)\.?\n", out)}
    ps, total = 16384, 17179869184
    used = (d["Pages wired down"] + d["Anonymous pages"] + d["Pages occupied by compressor"]) * ps
    return (total - used) / 1e9


def post(path, body, timeout=1200):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def last_stats(log):
    line = ""
    with open(log, errors="replace") as f:
        for l in f:
            if 'msg="Inkling2 expert cache"' in l:
                line = l
    return dict(re.findall(r"stats\.(\w+)=(\S+)", line))


def run(budget, mode, out, policy=""):
    need = FIXED_GB + budget / 1000 + MARGIN_GB
    have = reclaimable_gb()
    rec = {"budget_mb": budget, "mode": mode, "policy": policy, "reclaimable_gb": round(have, 2), "need_gb": round(need, 2)}
    if have < need:
        rec["skipped"] = "RAM gate"
        out.write(json.dumps(rec) + "\n"); out.flush(); print(rec); return
    log = os.path.join(HERE, f"serve-sweep-{budget}-{mode}{'-' + policy if policy else ''}.log")
    env = dict(os.environ, OLLAMA_INKLING_FAST_POLICY=policy)
    guard = subprocess.Popen(["zsh", os.path.join(HERE, "guarded_serve.sh"), str(PORT), str(budget), mode, log], env=env)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/version", timeout=1); break
            except Exception:
                time.sleep(0.5)
        rec["prompts"] = []
        for name, text, think, n in PROMPTS:
            r = post("/api/chat", {"model": "inkling2-mini:oq25e", "stream": False, "think": think,
                                   "messages": [{"role": "user", "content": text}],
                                   "options": {"num_predict": n, "num_ctx": 2048, "temperature": 0}})
            m = r.get("message", {})
            rec["prompts"].append({
                "name": name, "error": r.get("error"),
                "decode_tps": round(r.get("eval_count", 0) / max(r.get("eval_duration", 1), 1) * 1e9, 2),
                "prefill_tps": round(r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1), 1) * 1e9, 1),
                "tokens": r.get("eval_count"), "load_s": round(r.get("load_duration", 0) / 1e9, 1),
                "thinking": (m.get("thinking") or "")[:1500], "answer": (m.get("content") or "")[:800], "done": r.get("done_reason")})
        rec["stats"] = last_stats(log)
        rec["pressure"] = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                             capture_output=True, text=True).stdout)
        if "WATCHDOG" in open(log, errors="replace").read():
            rec["watchdog"] = True
    finally:
        guard.send_signal(signal.SIGTERM); guard.wait(timeout=30); time.sleep(3)
    out.write(json.dumps(rec) + "\n"); out.flush(); print(json.dumps(rec)[:400])


if __name__ == "__main__":
    with open(sys.argv[1], "a") as out:
        for spec in sys.argv[2:]:
            b, mode, *pol = spec.split(":")
            run(int(b), mode, out, pol[0] if pol else "")
