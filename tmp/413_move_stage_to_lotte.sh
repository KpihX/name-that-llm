#!/usr/bin/env bash
# Move the fully staged novel-pool experiment from barbue (now occupied by
# another user's ~21 GiB job) to genuinely idle lotte, host-to-host over the
# campus network. No local heavy compute; local box is orchestration-only.
set -euo pipefail

SRC="barbue.polytechnique.fr"
DST="lotte.polytechnique.fr"
R="/tmp/ntl/novelqwen"

ssh -o BatchMode=yes "$DST" "mkdir -p '$R/data' '$R/model' '$R/out' '$R/scripts' '$R/smoke'; ln -sfn /tmp/ntl/venv_uv '$R/venv'"
ssh -o BatchMode=yes "$SRC" "tar -C '$R' -cf - data model scripts" \
  | ssh -o BatchMode=yes "$DST" "tar -C '$R' -xf -"

# Confirm identical staged data/model and the patched reduced-footprint runner.
ssh -o BatchMode=yes "$DST" "cd '$R' && \
  echo '--- sha256 ---' && sha256sum '$R'/data/* '$R'/model/model.safetensors | head -10 && \
  echo '--- flags ---' && grep -n 'gradient-checkpointing\|--batch 4\|VRAM_CAP\|TRITON_CACHE_DIR' '$R/scripts/413_novelpool_qwen3emb06b_oof.py' '$R/scripts/413_run_all_folds.sh' | head -12 && \
  echo '--- gpu ---' && nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader && \
  echo '--- compute apps ---' && nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader && \
  echo '--- verify ---' && HF_HOME=/tmp/ntl/hf ./venv/bin/python '$R/scripts/413_novelpool_qwen3emb06b_oof.py' --verify-only --data '$R/data' | head -12"
