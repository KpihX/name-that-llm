#!/usr/bin/env bash
# Remote driver for the fold-held Qwen3-Embedding-0.6B OOF run (barbeau, /tmp/ntl only).
# Each fold is independently resumable via its atomic per-epoch checkpoint.
set -euo pipefail
# No expandable_segments / pinned-memory async copies: torch 2.15 + CUDA 13.2
# produced an illegal-address crash at batch 16 with those enabled.
unset PYTORCH_CUDA_ALLOC_CONF || true
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
ROOT=/tmp/ntl/ntl06b
PY="$ROOT/venv/bin/python"
SCRIPT="$ROOT/scripts/train_qwen3emb06b.py"
mkdir -p "$ROOT/out"
echo "$(date -u +%FT%TZ) driver start $(hostname)" | tee -a "$ROOT/out/driver.log"
for fold in 0 1 2 3 4; do
  for attempt in 1 2 3; do
    echo "$(date -u +%FT%TZ) fold $fold attempt $attempt begin" | tee -a "$ROOT/out/driver.log"
    "$PY" "$SCRIPT" --fold "$fold" --data "$ROOT/data" --model "$ROOT/model" \
      --out "$ROOT/out" --cap 2000 --epochs 2 --batch 8 --lr 2e-5 \
      --max-length 256 --amp bfloat16 --attn eager 2>&1 \
      | tee -a "$ROOT/out/fold_${fold}.log" || true
    if [ -f "$ROOT/out/qwen3emb06b_oof_f${fold}.npy" ]; then
      echo "$(date -u +%FT%TZ) fold $fold end (attempt $attempt)" | tee -a "$ROOT/out/driver.log"
      break
    fi
    echo "$(date -u +%FT%TZ) fold $fold attempt $attempt FAILED — retry from atomic checkpoint" \
      | tee -a "$ROOT/out/driver.log"
    sleep 10
  done
  if [ ! -f "$ROOT/out/qwen3emb06b_oof_f${fold}.npy" ]; then
    echo "$(date -u +%FT%TZ) fold $fold EXHAUSTED — no imputation, stopping" \
      | tee -a "$ROOT/out/driver.log"
    exit 3
  fi
done
"$PY" "$SCRIPT" --fold -1 --data "$ROOT/data" --out "$ROOT/out" \
  --dest "$ROOT/out/qwen3emb06b_oof.npy" 2>&1 | tee -a "$ROOT/out/assemble.log"
echo "$(date -u +%FT%TZ) driver done" | tee -a "$ROOT/out/driver.log"
