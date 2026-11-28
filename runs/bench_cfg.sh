#!/bin/zsh
# One bench per setting on a service-like scratch server (runs/serve_like_service.sh),
# stopped by the PID this script started.
# Usage: zsh runs/bench_cfg.sh <budget> <label> "<K=V ...>" [efforts] [adapter] [temperature]
# The body is one function, so zsh has read all of it before it runs (safe to edit mid-run).
here=${0:A:h}   # outside the function: inside, $0 is the function's name
main() {
  cd "$here/.."
  local budget=$1 label=$2 extra=$3 efforts=${4:-none,high} adapter=${5:-} temp=${6:-0}
  local log=runs/serve-r2-$label.log
  if curl -s -m 1 127.0.0.1:11502/api/version >/dev/null; then
    echo "port 11502 is already serving; not starting $label" >&2; return 1
  fi
  EXTRA="$extra" zsh runs/serve_like_service.sh $budget $log &
  local guard=$!
  for i in {1..60}; do curl -s 127.0.0.1:11502/api/version >/dev/null && break; sleep 1; done
  python3 -I runs/chat_bench.py --port 11502 --label $label --efforts $efforts ${adapter:+--adapter $adapter} \
    --temperature $temp --tokens 400 --log $log --out runs/chat-bench-r2.jsonl 2>&1 | grep -E "pooled|drafter"
  grep -c WATCHDOG $log | sed 's/^/watchdog trips: /'
  kill $guard; wait $guard 2>/dev/null
  for i in {1..20}; do curl -s -m 1 127.0.0.1:11502/api/version >/dev/null || break; sleep 1; done
}
main "$@"
