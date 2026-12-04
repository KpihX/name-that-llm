#!/usr/bin/env bash
# Stage the novel-pool Qwen3-Embedding-0.6B fold-held experiment on barbue.
# Local workstation is orchestration-only: this script only mkdir/scp/tar.
# All remote scratch lives under /tmp/ntl/novelqwen/ (NVMe, noquota, volatile).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="barbue.polytechnique.fr"
R="/tmp/ntl/novelqwen"
DATA_SRC="/tmp/opencode/newdata"

ssh -o BatchMode=yes "$HOST" "mkdir -p '$R/data' '$R/model' '$R/out' '$R/scripts'; ln -sfn /tmp/ntl/venv_uv '$R/venv'"

# Code (training extractor + remote driver).
tar -C "$ROOT/tmp" -cf - 413_novelpool_qwen3emb06b_oof.py 413_run_all_folds.sh \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/scripts' -xf -"

# Novel data (already downloaded/verified locally -- never re-download).
tar -C "$DATA_SRC" -cf - ntl_stage1_pool_union.parquet ntl_newauth_cg.csv \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"

# Canonical official train + utkarsh prompt-disjoint folds.
tar -C "$ROOT/assets/inputs/name-that-llm" -cf - train.csv \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"
tar -C "$ROOT/assets/inputs/utkarsh/ntl_lora_v3" -cf - folds.npy \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"

# Local Qwen3-Embedding-0.6B model (1.2 GB), staged once.
tar -C "$ROOT/assets/models/qwen3-embedding-0.6b" -cf - . \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/model' -xf -"

# Remote provenance check (no CUDA, no training).
ssh -o BatchMode=yes "$HOST" "cd '$R' && HF_HOME=/tmp/ntl/hf ./venv/bin/python '$R/scripts/413_novelpool_qwen3emb06b_oof.py' --verify-only --data '$R/data'"
