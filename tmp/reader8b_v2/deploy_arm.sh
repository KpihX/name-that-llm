#!/bin/bash
# Usage: deploy_arm.sh <host> <ARM> <env assignments...>
set -u
HOST="$1"; ARM="$2"; shift 2
cd ~/workspace/hackathon-llm || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST.polytechnique.fr" 'mkdir -p /tmp/ntl/reader8b/out2' || exit 1
scp -o BatchMode=yes reader8b/train_v2.py reader8b/x_chain_v2.sh reader8b/x_watch_v2.sh reader8b/folds.npy resources/name-that-llm/train.csv "$HOST.polytechnique.fr:/tmp/ntl/reader8b/" || exit 1
scp -o BatchMode=yes reader8b-manifest.tsv "$HOST.polytechnique.fr:/tmp/ntl/reader8b/manifest.tsv" || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST.polytechnique.fr" "cd /tmp/ntl/reader8b; bash -n x_chain_v2.sh || exit 1; sha256sum train_v2.py; setsid nohup env ARM=$ARM $* bash x_watch_v2.sh > out2/${ARM}_watch.log 2>&1 < /dev/null & echo launched-$ARM-\$!; sleep 4; tail -n 4 out2/${ARM}_watch.log; exit 0"
