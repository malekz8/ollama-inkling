#!/bin/zsh
# LoopCD / pass-count sweep on real weights, one process per setting (the
# settings are fixed per model load). Each run is teacher-forced against the
# 3-pass exact reference, so ppl_change is the setting's perplexity change
# versus today's model; the 3-pass omega-0 row is the baseline.
#   runs/loopcd_sweep.sh <budget_mb> "<passes>:<omega> ..."
# Example: runs/loopcd_sweep.sh 1000 "3:0.2 3:0.3 2:0 2:0.2 2:0.3"
set -u
cd "$(dirname "$0")/.."
budget=${1:-1000}
settings=${2:-"3:0 3:0.2 3:0.3 2:0 2:0.2 2:0.3"}
for s in ${=settings}; do
  passes=${s%%:*} omega=${s##*:}
  out=runs/kld-loopcd/p${passes}-w${omega}
  mkdir -p $out
  echo "== passes $passes omega $omega -> $out"
  OLLAMA_INKLING_PASSES=$passes OLLAMA_INKLING_LOOPCD_OMEGA=$omega \
    ./runs/inkling-kld -model inkling2-mini:oq4e -text runs/eval_text.txt -budget-mb $budget \
    -chunk-scratch-mb 256 -margin-gb ${MARGIN_GB:-2.0} -policies weight:0.08 -ref runs/kld-oq4e/ref.bin -out $out > $out/run.log 2>&1
  echo "exit $?"
  if [[ $passes != 3 || $omega != 0 ]] && ! grep -q "Inkling2 loop decoding" $out/run.log; then
    echo "ERROR: the setting did not reach the model (stale binary?)"; exit 1
  fi
  grep -o "Inkling2 loop decoding.*" $out/run.log | head -1
  grep -E "kld mean|profile per token|refused|rror" $out/run.log | tail -3
done
