#!/bin/bash
# Run the UNCAPPED full-pool ModernBERT-large fold-held training on a campus GPU host.
# Usage (from xssh): nohup bash /tmp/ntl/334_run_fullpool_fold.sh 0 >/dev/null 2>&1 &
# Scratch ONLY under /tmp/ntl/. Atomic checkpoints are written by the training
# script; this runner only records return codes and never imputes a failed fold.
set -u
cd /tmp/ntl || exit 9
export HF_HOME=/tmp/ntl/hf
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export UV_CACHE_DIR=/tmp/ntl/uv-cache

OUT=/tmp/ntl/out/run84
mkdir -p "$OUT"

# Preflight: data must exist, GPU must have >=20 GiB free, no stale process.
for f in train.csv ntl_open_pool.parquet folds.npy; do
    if [ ! -s "/tmp/ntl/data/$f" ]; then
        printf 'PREFLIGHT_FAIL missing data/%s %s\n' "$f" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/runner.log"
        exit 8
    fi
done
free_gib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$free_gib" -lt 20000 ]; then
    printf 'PREFLIGHT_FAIL gpu_free=%sMiB %s\n' "$free_gib" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/runner.log"
    exit 7
fi

printf 'RUN_START %s folds=%s gpu_free=%sMiB\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" "$free_gib" >> "$OUT/runner.log"
for f in "$@"; do
    log="$OUT/run_f${f}.log"
    printf '=== START fold %s cap=NONE epochs=1 batch=8 %s ===\n' "$f" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
    /tmp/ntl/venv/bin/python /tmp/ntl/338_fullpool_modernbert_large_oof.py \
        --fold "$f" \
        --data /tmp/ntl/data \
        --out "$OUT" \
        --cap -1 \
        --epochs 1 \
        --batch 8 \
        --lr 2e-5 \
        >> "$log" 2>&1
    rc=$?
    printf '=== END fold %s rc=%s %s ===\n' "$f" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
    printf 'FOLD_RC %s %s\n' "$f" "$rc" >> "$OUT/runner.log"
done
printf 'ALL_DONE %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/runner.log"
: > "$OUT/ALL_DONE.flag"
