#!/usr/bin/env bash
# 71_watch_extended.sh - fire the extended multi-backbone ensemble (exp67) as soon as
# the ntl-public-heads archive is unzipped. Independent of watcher 66.
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
HEADS="assets/inputs/ntl_public_heads/name-that-llm-train-lora24-s7/lora_out/job_0/valid_features.npz"
echo "=== extended watcher start $(date) ==="
for i in $(seq 1 300); do
  if [ -f "$HEADS" ]; then
    echo "=== heads ready $(date) ==="
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u tmp/67_extended_ensemble.py 2>&1 | tee tmp/67_extended_ensemble.log
    echo "=== extended done $(date) ==="
    exit 0
  fi
  sleep 15
done
echo "=== extended watcher TIMEOUT $(date) ==="
