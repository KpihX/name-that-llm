#!/bin/bash
# Run one fold of the uncapped full-pool DeBERTa-v3-large OOF on a campus GPU host.
# Usage: nohup bash /tmp/ntl/350_run_fullpool_deberta.sh 0 >/dev/null 2>&1 &
# Scratch is /tmp/ntl/ ONLY. Every fold has its own append-only log and writes
# atomic artifacts under /tmp/ntl/out/fullpool_deberta/. A DONE_f<N>.flag is
# touched only when the fold exited 0; failures are logged, never imputed.
set -u
cd /tmp/ntl || exit 9
export HF_HOME=/tmp/ntl/hf
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
OUT=/tmp/ntl/out/fullpool_deberta
mkdir -p "$OUT"
printf 'RUN_START %s folds=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$OUT/runner.log"
for f in "$@"; do
    log="$OUT/run_f${f}.log"
    printf '=== START fold %s %s ===\n' "$f" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
    /tmp/ntl/venv/bin/python /tmp/ntl/350_fullpool_deberta_oof.py \
        --fold "$f" \
        --data /tmp/ntl/data \
        --out "$OUT" \
        --cap none \
        --epochs 1 \
        --batch 8 \
        --lr 2e-5 \
        >> "$log" 2>&1
    rc=$?
    printf '=== END fold %s rc=%s %s ===\n' "$f" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
    if [ "$rc" -eq 0 ]; then
        : > "$OUT/DONE_f${f}.flag"
    else
        printf 'FAILED fold %s rc=%s %s\n' "$f" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/runner.log"
    fi
done
