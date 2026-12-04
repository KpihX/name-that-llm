#!/usr/bin/env bash
# Collect the remote fold-held OOF atomically, then run the two mandatory local
# checks: canonical k=2 gate (F1/F2/F3) and 5-seed + outer1-4 stability.
# Local workstation does only the light metric work; no push/submit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${NOVELQWEN_HOST:-lotte.polytechnique.fr}"
R="/tmp/ntl/novelqwen"
OUT="$ROOT/assets/outputs"
NAME="novelpool_qwen3emb"

xssh -m "${HOST%.polytechnique.fr}" cp ":$R/out/novelpool_qwen3emb_oof.npy" "$OUT/${NAME}_oof.npy.tmp"
mv "$OUT/${NAME}_oof.npy.tmp" "$OUT/${NAME}_oof.npy"
for f in 0 1 2 3 4; do
  xssh -m "${HOST%.polytechnique.fr}" cp ":$R/out/novelpool_qwen3emb_f${f}_meta.json" "$OUT/${NAME}_f${f}_meta.json.tmp"
  mv "$OUT/${NAME}_f${f}_meta.json.tmp" "$OUT/${NAME}_f${f}_meta.json"
  xssh -m "${HOST%.polytechnique.fr}" cp ":$R/out/run_f${f}.log" "$ROOT/tmp/413_run_f${f}.log.tmp"
  mv "$ROOT/tmp/413_run_f${f}.log.tmp" "$ROOT/tmp/413_run_f${f}.log"
done

cd "$ROOT"
OMP_NUM_THREADS=1 .venv/bin/python scripts/canonical_gate.py \
  --signal "$OUT/${NAME}_oof.npy" --name "$NAME" \
  --out "$OUT/canonical_gate_${NAME}.json"
OMP_NUM_THREADS=1 .venv/bin/python tmp/379_signal_stability.py \
  --signal "$OUT/${NAME}_oof.npy" --name "$NAME" \
  --out "$OUT/${NAME}_stability_meta.json"
OMP_NUM_THREADS=1 .venv/bin/python tmp/413_perclass_recall.py \
  --signal "$OUT/${NAME}_oof.npy" \
  --out "$OUT/${NAME}_perclass_recall.json"
