#!/bin/zsh
# LaunchAgent entry point: `ollama serve` plus a memory watchdog. On 5 s of CRITICAL memory pressure it
# stops the server's model runner children only; the server keeps serving and reloads on the next request.
dir="${0:A:h}"
"$dir/ollama" serve &
srv=$!
trap 'kill $srv 2>/dev/null; wait $srv; exit 0' INT TERM
critical=0
while kill -0 $srv 2>/dev/null; do
  if [[ $(sysctl -n kern.memorystatus_vm_pressure_level) -ge 4 ]]; then
    critical=$((critical + 1))
    if [[ $critical -ge 5 ]]; then
      echo "$(date '+%F %T') WATCHDOG: critical memory pressure for 5 s, stopping the model runner" >&2
      pkill -P $srv
      critical=0
    fi
  else
    critical=0
  fi
  sleep 1
done
wait $srv
