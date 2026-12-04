#!/usr/bin/env bash
# Local, orchestration-only evaluation of the 420 grouped-sampling OOF arms.
# Reads only atomic OOF artifacts under assets/outputs/420_*; writes only NEW
# assets/outputs/420_*_gate.json / 420_*_stability_meta.json reports.
# No Kaggle writes, no docs/nbs/scripts edits, no promotion.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=".venv/bin/python"
OUT="assets/outputs"

for arm in grouped_k2 flat_k2 grouped_k3 flat_k3; do
  sig="$OUT/420_${arm}_oof.npy"
  if [ ! -f "$sig" ]; then echo "MISSING $sig -- copy artifacts back first" >&2; exit 2; fi
  echo "=== GATE $arm ==="
  OMP_NUM_THREADS=1 $PY scripts/canonical_gate.py --signal "$sig" --name "$arm" \
    --out "$OUT/420_${arm}_gate.json"
done

# Stability: fresh-seed blocks + outer1-4, applied to the grouped arms only.
for arm in grouped_k2 grouped_k3; do
  echo "=== STABILITY $arm ==="
  OMP_NUM_THREADS=1 $PY tmp/379_signal_stability.py \
    --signal "$OUT/420_${arm}_oof.npy" --name "$arm" \
    --out "$OUT/420_${arm}_stability_meta.json"
done

echo "420 EVAL DONE"
