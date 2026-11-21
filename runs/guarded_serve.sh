#!/bin/zsh
# Start the fork's server for a real-weights test, with a memory watchdog.
# Kills only the server it started (and its runner children) when macOS memory
# pressure turns critical (kern.memorystatus_vm_pressure_level = 4).
# Usage: guarded_serve.sh <port> <budget_mb> <mode> <logfile>
port=$1 budget=$2 mode=$3 log=$4
cd "${0:A:h}/.."
OLLAMA_HOST=127.0.0.1:$port OLLAMA_NOPRUNE=1 OLLAMA_KEEP_ALIVE=5m OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_NUM_PARALLEL=1 OLLAMA_DEBUG=1 \
OLLAMA_INKLING_EXPERT_BUDGET_MB=$budget OLLAMA_INKLING_EXPERT_MODE=$mode \
  ./ollama serve > "$log" 2>&1 &
srv=$!
echo "server pid $srv" >&2
trap 'pkill -P $srv 2>/dev/null; kill $srv 2>/dev/null; exit 0' INT TERM
# A short critical spike that settles is fine (user, 2026-11-21): stop only
# after 5 consecutive critical readings, one second apart.
critical=0
while kill -0 $srv 2>/dev/null; do
  lvl=$(sysctl -n kern.memorystatus_vm_pressure_level)
  if [[ $lvl -ge 4 ]]; then
    critical=$((critical + 1))
    if [[ $critical -ge 5 ]]; then
      echo "$(date +%T) WATCHDOG: critical memory pressure for 5 s, stopping server $srv" | tee -a "$log" >&2
      pkill -P $srv; kill $srv; exit 3
    fi
  else
    critical=0
  fi
  sleep 1
done
