#!/usr/bin/env bash
# Remote driver for exp350: fold-0 ModernBERT-large, max_length=512, batch 4, 1 epoch.
# Heavy compute runs ONLY on the xssh host under /tmp/ntl/ scratch.
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF || true
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/tmp/ntl/ml512/hf
# Triton/Inductor compile cache must stay on the local NVMe: the NFS home has a
# strict 30 GiB quota and a full ~/.triton/cache aborts SDPA with ENOSPC.
export TRITON_CACHE_DIR=/tmp/ntl/ml512/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/ml512/triton/inductor
ROOT=/tmp/ntl/ml512
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
PY="$ROOT/venv/bin/python"
echo "$(date -u +%FT%TZ) ml512 fold0 start $(hostname)" | tee -a "$ROOT/out/driver.log"
"$PY" "$ROOT/scripts/350_ml512_fold0.py" \
  --fold 0 --data "$ROOT/data" --model "$ROOT/model" --out "$ROOT/out" \
  --cap 2000 --epochs 1 --batch 4 --lr 2e-5 --max-length 512 --amp fp32 \
  2>&1 | tee -a "$ROOT/out/run_f0.log"
echo "$(date -u +%FT%TZ) ml512 fold0 end" | tee -a "$ROOT/out/driver.log"
