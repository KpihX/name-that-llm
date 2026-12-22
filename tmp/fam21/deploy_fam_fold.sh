#!/bin/bash
# Usage: deploy_fam_fold.sh <host> <arm> <fold> <hf_repo> <pool_csv> <targets> <files_list>
# Sequential SSH only, one host at a time. Root /tmp/ntl/fam21-<arm>
set -u
HOST="$1"; ARM="$2"; FOLD="$3"; HF_REPO="$4"; POOL="$5"; TARGETS="$6"; FILES="$7"
ROOT="/tmp/ntl/fam21-$ARM"
cd ~/workspace/hackathon-llm || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST.polytechnique.fr" "mkdir -p $ROOT/out; if pgrep -af 'train_fam.py|x_watch_fam|x_chain_fam' | grep -v pgrep; then echo DUPLICATE-RISK-ABORT; exit 9; fi; echo no-existing-job; nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader; df -BG --output=avail /tmp | tail -1" || exit 1
scp -o BatchMode=yes -o ConnectTimeout=15 fam21/train_fam.py fam21/x_chain_fam.sh fam21/x_watch_fam.sh reader8b/folds2.npy resources/name-that-llm/train.csv "$HOST.polytechnique.fr:$ROOT/" || exit 1
scp -o BatchMode=yes -o ConnectTimeout=15 "fam21/$FILES" "$HOST.polytechnique.fr:$ROOT/files.txt" || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST.polytechnique.fr" "cd $ROOT; cp folds2.npy folds.npy; sha256sum train_fam.py folds.npy; bash -n x_chain_fam.sh x_watch_fam.sh && echo bash_ok; wc -l files.txt train.csv; setsid nohup env READER_ROOT=$ROOT OUTDIR=out ARM=$ARM FOLD=$FOLD HF_REPO=$HF_REPO POOL_CSV=$POOL TARGET_MODULES=$TARGETS bash x_watch_fam.sh > out/${ARM}_f${FOLD}_watch.log 2>&1 < /dev/null & echo watcher-\$!; sleep 8; tail -n 5 out/${ARM}_f${FOLD}_watch.log; tail -n 5 out/${ARM}_f${FOLD}_chain.log 2>/dev/null"
