#!/bin/bash
# Usage: deploy_arm3.sh <host> <root> <manifest.tsv> <ARM> <env assignments...>
set -u
HOST="$1"; ROOT="$2"; MANIFEST="$3"; ARM="$4"; shift 4
cd ~/workspace/hackathon-llm || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST.polytechnique.fr" "mkdir -p $ROOT/out3" || exit 1
scp -o BatchMode=yes reader8b/train_v3.py reader8b/x_chain_v3.sh reader8b/x_watch_v3.sh reader8b/folds.npy resources/name-that-llm/train.csv "$HOST.polytechnique.fr:$ROOT/" || exit 1
scp -o BatchMode=yes "$MANIFEST" "$HOST.polytechnique.fr:$ROOT/manifest.tsv" || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST.polytechnique.fr" "cd $ROOT; bash -n x_chain_v3.sh && bash -n x_watch_v3.sh || exit 1; sha256sum train_v3.py; setsid nohup env READER_ROOT=$ROOT OUTDIR=out3 ARM=$ARM $* bash x_watch_v3.sh > out3/${ARM}_watch.log 2>&1 < /dev/null & echo launched-$ARM-\$!; sleep 4; tail -n 4 out3/${ARM}_watch.log; exit 0"
