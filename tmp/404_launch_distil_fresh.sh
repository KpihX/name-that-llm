#!/usr/bin/env bash
# Launch command template for fold-held DistilBERT OOF on freshly-uv-built venvs.
# Usage through xssh: xssh -m <host> run '<line with FOLD replaced>'
# folds: 2->ombrette, 3->epervier, 4->quetzal
COMMON='cd /tmp/ntl && USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/ntl/hf XDG_CACHE_HOME=/tmp/ntl/cache UV_CACHE_DIR=/tmp/ntl/uv_cache TRITON_CACHE_DIR=/tmp/ntl/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor TMPDIR=/tmp OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0'
LAUNCH='setsid -f /tmp/ntl/venv_distil/bin/python -u /tmp/ntl/ntl06b/scripts/train_bge_fold.py --fold FOLD --data /tmp/ntl/ntl06b/data --model /tmp/ntl/ntl06b/model_distil --out /tmp/ntl/ntl06b/out_distil --cap 2000 --epochs 2 --batch 8 --lr 2e-5 --max-length 256 --amp bfloat16 --attn eager --pin-memory > /tmp/ntl/ntl06b/out_distil/run_distil_fFOLD.log 2>&1 < /dev/null; echo LAUNCH_FOLD_FOLD; sleep 3; pgrep -af "train_bge_fold.py --fold FOLD" | head -2; nvidia-smi --query-gpu=memory.used --format=csv,noheader'

for spec in 'ombrette:2' 'epervier:3' 'quetzal:4'; do
  host=${spec%:*}
  fold=${spec#*:}
  printf '%s -> %s; %s\n' "$host" "$COMMON" "${LAUNCH//FOLD/$fold}"
done
