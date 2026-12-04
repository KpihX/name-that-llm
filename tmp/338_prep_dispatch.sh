#!/bin/bash
# Prepare secondary hosts for folds 1-4 (venv + data + scripts). SETUP ONLY:
# no training is launched here; that happens only after the fold0 go/no-go gate.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 9
for h in barbue ablette verdier faisan; do
    echo "=== PREP $h $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    xssh -m "$h" run 'mkdir -p /tmp/ntl' >/dev/null 2>&1
    xssh -m "$h" scp tmp/338_prep_host.sh :/tmp/ntl/338_prep_host.sh >/dev/null 2>&1
    xssh -m "$h" run 'nohup bash /tmp/ntl/338_prep_host.sh >/dev/null 2>&1 & echo PREP_STARTED' 2>&1 | tail -1
    xssh -m "$h" run 'mkdir -p /tmp/ntl/data /tmp/ntl/out/run84' >/dev/null 2>&1
    xssh -m "$h" scp assets/inputs/name-that-llm/train.csv :/tmp/ntl/data/train.csv >/dev/null 2>&1
    xssh -m "$h" scp assets/inputs/open_pool/ntl_open_pool.parquet :/tmp/ntl/data/ntl_open_pool.parquet >/dev/null 2>&1
    xssh -m "$h" scp assets/inputs/utkarsh/ntl_lora_v3/folds.npy :/tmp/ntl/data/folds.npy >/dev/null 2>&1
    xssh -m "$h" scp tmp/338_fullpool_modernbert_large_oof.py :/tmp/ntl/338_fullpool_modernbert_large_oof.py >/dev/null 2>&1
    xssh -m "$h" scp tmp/338_run_fullpool_fold.sh :/tmp/ntl/338_run_fullpool_fold.sh >/dev/null 2>&1
    xssh -m "$h" run 'chmod +x /tmp/ntl/338_run_fullpool_fold.sh; ls -la /tmp/ntl/data/ | tail -3; tail -2 /tmp/ntl/prep.log 2>/dev/null' 2>&1 | tail -5
done
echo "PREP_DISPATCH_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
