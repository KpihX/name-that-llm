#!/usr/bin/env bash
# 66_autorun_when_ready.sh - wait for the two Kaggle downloads to finish unzipping,
# then run the multi-LoRA ensemble (exp64) and the multi-fold robustness (exp65).
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
INSTYLE="assets/inputs/lora_instyle/fold0/validation_features.npz"
HEADS="assets/inputs/ntl_public_heads/name-that-llm-train-lora24-s7/lora_out/job_0/valid_features.npz"
echo "=== autorun watcher start $(date) ==="
for i in $(seq 1 240); do
  ok=1
  [ -f "$INSTYLE" ] || ok=0
  [ -f "$HEADS" ] || ok=0
  if [ "$ok" -eq 1 ]; then
    echo "=== both ready at $(date) ==="
    break
  fi
  sleep 15
done
echo "=== exp64 multi-LoRA ensemble $(date) ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u tmp/64_multilora_ensemble.py 2>&1 | tee tmp/64_multilora_ensemble.log
echo "=== exp65 multi-fold robustness $(date) ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u tmp/65_multifold_robustness.py 2>&1 | tee tmp/65_multifold_robustness.log
echo "=== autorun done $(date) ==="
