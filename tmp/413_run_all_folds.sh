#!/usr/bin/env bash
# Remote driver (runs on barbue only): five sequential fold-held trainings,
# then a guarded OOF assembly. Each fold has atomic per-epoch checkpoints and
# atomic per-fold logits, so a re-dispatch resumes instead of recomputing.
set -euo pipefail

R="/tmp/ntl/novelqwen"
cd "$R"
export HF_HOME=/tmp/ntl/hf
export TRITON_CACHE_DIR=/tmp/ntl/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor
export XDG_CACHE_HOME=/tmp/ntl/cache
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

PY="$R/venv/bin/python"
SCRIPT="$R/scripts/413_novelpool_qwen3emb06b_oof.py"

for f in 0 1 2 3 4; do
  echo "=== fold $f start $(date -u +%FT%TZ) ===" >&2
  "$PY" "$SCRIPT" \
    --fold "$f" --data "$R/data" --model "$R/model" --out "$R/out" \
    --cap 2000 --epochs 2 --batch 4 --lr 2e-5 --max-length 256 \
    --amp bfloat16 --attn eager --gradient-checkpointing --log-every 1000 \
    > "$R/out/run_f${f}.log" 2>&1
  echo "=== fold $f done $(date -u +%FT%TZ) ===" >&2
done

"$PY" "$SCRIPT" --fold -1 --data "$R/data" --out "$R/out" \
  --dest "$R/out/novelpool_qwen3emb_oof.npy" > "$R/out/assemble.log" 2>&1
echo "DONE $(date -u +%FT%TZ)" > "$R/out/DONE"
