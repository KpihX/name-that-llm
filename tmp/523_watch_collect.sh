#!/usr/bin/env bash
# exp523: wait for the remote DONE sentinel, then collect and gate locally.
# Launched once in native shell background; completion notification returns control.
# No tmux, no local heavy compute, no manual short-interval polling from the agent.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
HOST="baudroie"
R="/tmp/ntl/knnretr"
SENT="$R/out/DONE"

echo "=== waiting for remote sentinel $SENT ==="
for i in $(seq 1 180); do
  if xssh -m "$HOST" run "test -s '$SENT' && echo READY" 2>/dev/null | grep -q READY; then
    echo "READY at $(date -u +%FT%TZ)"
    break
  fi
  sleep 10
done
if ! xssh -m "$HOST" run "test -s '$SENT' && echo READY" 2>/dev/null | grep -q READY; then
  echo "TIMEOUT waiting for remote sentinel"; exit 4
fi

echo "=== collect artifacts ==="
bash tmp/523_collect.sh

echo "=== exact canonical gates (F1/F2/F3) ==="
for arm in raw_k5 raw_k20 fam_k5 fam_k20; do
  name="knnretr_${arm}"
  echo "--- $name ---"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python scripts/canonical_gate.py \
    --signal "assets/outputs/${name}_oof.npy" --name "$name" \
    --out "assets/outputs/${name}_gate.json" 2>&1 | tail -45
done

echo "=== strict fresh-seed / prompt-disjoint stability ==="
for arm in raw_k5 raw_k20 fam_k5 fam_k20; do
  name="knnretr_${arm}"
  echo "--- $name ---"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python tmp/379_signal_stability.py \
    --signal "assets/outputs/${name}_oof.npy" --name "$name" \
    --out "assets/outputs/${name}_stability_meta.json" 2>&1 | tail -15
done

echo "=== FAM+GLM combo vs mandatory control 0.768475 ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python tmp/523_combo.py --out assets/outputs/knnretr_combo_meta.json

echo "=== final summary ==="
OMP_NUM_THREADS=1 .venv/bin/python tmp/523_finalize.py
echo "ALL_523_ANALYSIS_DONE $(date -u +%FT%TZ)"
