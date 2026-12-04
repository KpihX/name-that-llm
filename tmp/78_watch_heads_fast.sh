#!/usr/bin/env bash
# 78_watch_heads_fast.sh - fire the decisive OOF center+Hungarian experiment when the
# 10 individual files arrive in heads_fast (full zips were cancelled as redundant).
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
D="assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
echo "=== heads_fast watcher start $(date) ==="
for i in $(seq 1 240); do
  n=$(find "$D" -name "*.npz" ! -name "*.kaggle-partial" 2>/dev/null | wc -l)
  if [ "$n" -ge 10 ]; then
    echo "=== 10 files ready $(date) ==="
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u tmp/74_oof_centerhung_crossfit.py 2>&1 | tee tmp/74_oof_centerhung_crossfit.log
    echo "=== extended ensemble $(date) ==="
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u tmp/67_extended_ensemble.py 2>&1 | tee tmp/67_extended_ensemble.log
    echo "=== done $(date) ==="
    exit 0
  fi
  sleep 15
done
echo "=== TIMEOUT $(date) n=$n ==="
