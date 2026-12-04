#!/usr/bin/env bash
# Orchestration helper: exact per-host commands for the 5 fold-held DistilBERT OOF runs.
# Run each line through `xssh -m <host> run '<line>'`. Never run locally.
# fold0 -> barbue, fold1 -> barbeau, fold2 -> ombrette, fold3 -> epervier, fold4 -> quetzal
set -euo pipefail
COMMON='cd /tmp/ntl && USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/ntl/hf XDG_CACHE_HOME=/tmp/ntl/cache UV_CACHE_DIR=/tmp/ntl/uv-cache-uv TRITON_CACHE_DIR=/tmp/ntl/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor TMPDIR=/tmp OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0'
LAUNCH='nohup /tmp/ntl/venv_uv/bin/python -u /tmp/ntl/ntl06b/scripts/train_bge_fold.py --fold FOLD --data /tmp/ntl/ntl06b/data --model /tmp/ntl/ntl06b/model_distil --out /tmp/ntl/ntl06b/out_distil --cap 2000 --epochs 2 --batch 8 --lr 2e-5 --max-length 256 --amp bfloat16 --attn eager --pin-memory > /tmp/ntl/ntl06b/out/run_distil_fFOLD.log 2>&1 < /dev/null &'

for spec in 'barbue:0' 'barbeau:1' 'ombrette:2' 'epervier:3' 'quetzal:4'; do
  host=${spec%:*}
  fold=${spec#*:}
  line=${COMMON}'; '${LAUNCH//FOLD/$fold}
  printf '%s -> %s\n' "$host" "$line"
done
