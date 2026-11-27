#!/bin/zsh
# GSM8K-30 task gate (1,500-token cap) for the 20 tok/s settings, one scratch
# server per setting on port 11502 (guarded_serve.sh: memory watchdog). Each
# server is stopped by the PID this script started, nothing else.
# Usage: zsh runs/gate_20t.sh label budget "ENV=val ENV=val" [label budget "env"]...
cd "${0:A:h}/.."
mkdir -p runs/gate-20t
while (( $# >= 3 )); do
  label=$1 budget=$2 envs=$3
  shift 3
  log=runs/gate-20t/serve-$label.log
  env OLLAMA_CONTEXT_LENGTH=8192 ${=envs} zsh runs/guarded_serve.sh 11502 $budget threshold $log &
  guard=$!
  for i in {1..60}; do curl -s 127.0.0.1:11502/api/version >/dev/null && break; sleep 1; done
  echo "== $label (budget $budget, $envs)"
  python3 -I runs/loopcd_gate.py --port 11502 --model inkling2-mini:oq4e-mtp --label $label \
    --out runs/gate-20t/$label.jsonl --n-code 0 --n-math 30 --max-tokens 1500 2>&1 | tail -4
  kill $guard; wait $guard 2>/dev/null
  for i in {1..20}; do curl -s -m 1 127.0.0.1:11502/api/version >/dev/null || break; sleep 1; done
done
