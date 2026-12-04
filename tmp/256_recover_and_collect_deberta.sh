#!/usr/bin/env zsh
# Recover fold logits written by the pre-fix np.save path, copy them locally,
# then assemble/guard/score the full DeBERTa OOF signal with the canonical gate.
# Usage: zsh tmp/256_recover_and_collect_deberta.sh
set -e
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
mkdir -p assets/inputs/deberta_pool

typeset -A HOST=(0 murene 1 sole 3 roussette)
for f in 0 1 3; do
  h=${HOST[$f]}
  echo "=== fold $f on $h ==="
  xssh -m "$h" run "test -f /tmp/ntl/out/deberta_pool_oof_f${f}.npy.tmp.npy && mv /tmp/ntl/out/deberta_pool_oof_f${f}.npy.tmp.npy /tmp/ntl/out/deberta_pool_oof_f${f}.npy; ls -lh /tmp/ntl/out/deberta_pool_oof_f${f}.npy" 2>&1 | tail -2
  xssh -m "$h" scp ":/tmp/ntl/out/deberta_pool_oof_f${f}.npy" assets/inputs/deberta_pool/
done

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python tmp/255_collect_deberta.py \
  --folds-dir assets/inputs/deberta_pool \
  --out assets/outputs/deberta_pool_oof_logits.npy \
  --meta assets/outputs/deberta_pool_guard_meta.json
