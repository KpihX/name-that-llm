#!/usr/bin/env bash
# Tiny remote smoke test of the exact reduced-footprint training path before
# the five full folds: 64 rows, 1 epoch, batch 4, gradient checkpointing.
# Writes only under /tmp/ntl/novelqwen/smoke/ (never the full run's out/).
set -euo pipefail

R="/tmp/ntl/novelqwen"
ssh -o BatchMode=yes lotte.polytechnique.fr "mkdir -p '$R/smoke'"
ssh -o BatchMode=yes lotte.polytechnique.fr "cd '$R' && HF_HOME=/tmp/ntl/hf TRITON_CACHE_DIR=/tmp/ntl/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor XDG_CACHE_HOME=/tmp/ntl/cache OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  ./venv/bin/python '$R/scripts/413_novelpool_qwen3emb06b_oof.py' \
  --fold 0 --data '$R/data' --model '$R/model' --out '$R/smoke' \
  --cap 2000 --epochs 1 --batch 4 --lr 2e-5 --max-length 256 \
  --amp bfloat16 --attn eager --gradient-checkpointing \
  --max-train-rows 64 --log-every 1 > '$R/smoke/smoke.log' 2>&1; \
  echo '=== smoke meta ==='; cat '$R/smoke/novelpool_qwen3emb_f0_meta.json'; \
  echo '=== gpu used (MiB) ==='; nvidia-smi --query-gpu=memory.used --format=csv,noheader"
