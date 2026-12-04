#!/usr/bin/env bash
# Stage the 420 grouped-sampling experiment on mouette (the only assigned host).
# Local workstation is orchestration-only: this script only mkdir/scp/tar/launch.
# All remote scratch lives under /tmp/ntl/ntl420/ (NVMe, noquota, volatile).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="mouette.polytechnique.fr"
R="/tmp/ntl/ntl420"
PY="/tmp/ntl/venv_512/bin/python"

# 1. Clean any stale 420 scratch, create fresh dirs (never touch other peers).
ssh -o BatchMode=yes "$HOST" "rm -rf '$R' && mkdir -p '$R/data' '$R/out' '$R/scripts'"

# 2. Code (worker + canonical gate imported for CLASSES, never retyped).
tar -C "$ROOT/tmp" -cf - 420_grouped_novel_oof.py \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/scripts' -xf -"
tar -C "$ROOT/scripts" -cf - canonical_gate.py \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"

# 3. Data already downloaded/verified locally -- never re-download.
tar -C /tmp/opencode/newdata/412 -cf - novel_pool.parquet \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"
tar -C "$ROOT/assets/outputs" -cf - novelpool_qwen3emb_prompt_map.parquet \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf - && mv -f '$R/data/novelpool_qwen3emb_prompt_map.parquet' '$R/data/prompt_map.parquet'"
tar -C "$ROOT/assets/inputs/name-that-llm" -cf - train.csv \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"
tar -C "$ROOT/assets/inputs/utkarsh/ntl_lora_v3" -cf - folds.npy \
  | ssh -o BatchMode=yes "$HOST" "tar -C '$R/data' -xf -"

# 4. Remote provenance/alignment check (no fitting).
ssh -o BatchMode=yes "$HOST" "cd '$R' && OMP_NUM_THREADS=2 $PY -u '$R/scripts/420_grouped_novel_oof.py' --verify-only --data-dir '$R/data' --novel '$R/data/novel_pool.parquet' --prompt-map '$R/data/prompt_map.parquet' --out-dir '$R/out'"

echo "STAGED to $HOST:$R"
