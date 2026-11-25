#!/bin/zsh
# Per-visit-group KLD sensitivity: raise one group's tau, the rest stay at the
# base tau, teacher-forced against the exact reference. One process, one
# policy per group (the KLD tool runs the policies one after another).
set -u
cd "$(dirname "$0")/.."
budget=${1:-1000} hi=${2:-0.16} base=${3:-0.08}
groups=(0-5 6-17 18-29 30-41 42-47)
pols=""
for g in $groups; do pols+="weight:${base}+v${g}=${hi},"; done
pols=${pols%,}
mkdir -p runs/kld-visit-sens
./runs/inkling-kld -model inkling2-mini:oq4e -text runs/eval_text.txt -budget-mb $budget -chunk-scratch-mb ${CHUNK_MB:-256} \
  -margin-gb ${MARGIN_GB:-2.0} -policies "$pols" -ref runs/kld-oq4e/ref.bin -out runs/kld-visit-sens > runs/kld-visit-sens/run.log 2>&1
echo "exit $?"
grep -E "kld mean|refused|rror" runs/kld-visit-sens/run.log
