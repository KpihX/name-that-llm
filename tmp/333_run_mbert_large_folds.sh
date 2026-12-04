#!/bin/bash
# Run one host's share of the fold-held ModernBERT-large OOF training.
# Usage: nohup bash /tmp/ntl/333_run_mbert_large_folds.sh 0 1 2 >/dev/null 2>&1 &
# Each fold has its own append-only log and writes atomic artifacts under
# /tmp/ntl/out/mbert_large/. The ALL_DONE.flag is touched only after every
# requested fold has exited (success or failure); per-fold return codes are
# logged so a failed fold is never silently imputed.
set -u
cd /tmp/ntl || exit 9
export HF_HOME=/tmp/ntl/hf
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
OUT=/tmp/ntl/out/mbert_large
mkdir -p "$OUT"
printf 'RUN_START %s folds=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$OUT/runner.log"
for f in "$@"; do
    log="$OUT/run_f${f}.log"
    printf '=== START fold %s %s ===\n' "$f" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
    /tmp/ntl/venv/bin/python /tmp/ntl/333_modernbert_large_pool_oof.py \
        --fold "$f" \
        --data /tmp/ntl/data \
        --out "$OUT" \
        --cap 2000 \
        --epochs 2 \
        --batch 8 \
        --lr 2e-5 \
        >> "$log" 2>&1
    rc=$?
    printf '=== END fold %s rc=%s %s ===\n' "$f" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
done
printf 'ALL_DONE %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/runner.log"
: > "$OUT/ALL_DONE.flag"
