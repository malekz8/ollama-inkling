#!/bin/zsh
# LoopCD accuracy gate: one scratch server per omega (the setting is fixed per
# model load), the same task subset for each, then stop the server.
#   runs/loopcd_gate.sh <budget_mb> "<omega> ..."     e.g. runs/loopcd_gate.sh 2000 "0 0.2 0.3"
set -u
cd "$(dirname "$0")/.."
budget=${1:-2000}
omegas=${2:-"0 0.2 0.3"}
port=11502
mkdir -p runs/loopcd-gate
for w in ${=omegas}; do
  log=runs/loopcd-gate/serve-w$w.log
  OLLAMA_INKLING_LOOPCD_OMEGA=$w zsh runs/guarded_serve.sh $port $budget threshold $log &
  guard=$!
  for i in $(seq 1 60); do curl -s 127.0.0.1:$port/api/version >/dev/null && break; sleep 1; done
  echo "== omega $w (server guard $guard)"
  python3 -I runs/loopcd_gate.py --port $port --label w$w --out runs/loopcd-gate/w$w.jsonl ${=GATE_ARGS:-} 2>&1 | tail -4
  grep -o "Inkling2 loop decoding.*" $log | head -1
  kill -TERM $guard; wait $guard 2>/dev/null
  for i in $(seq 1 30); do curl -s 127.0.0.1:$port/api/version >/dev/null || break; sleep 1; done
done
