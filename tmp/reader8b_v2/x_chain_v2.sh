#!/bin/bash
# Usage: ARM=fullce EPOCHS=4 bash x_chain_v2.sh   (detache setsid)
# Env passes: BS LR_ADAPTER LR_HEAD LORA_R FREEZE_LORA SEED LABEL_SMOOTH WD FOLDS_LIST
set -u
ARM="${ARM:?}"; ROOT=/tmp/ntl/reader8b; cd "$ROOT" || exit 1
exec 9>"$ROOT/.chain2.lock"; flock -n 9 || { echo "chaine deja en cours"; exit 3; }
log(){ echo "[$(date '+%F %T')] $ARM $*"; }
H=$(date +%H%M); if [ "$H" -ge 0630 ] && [ "$H" -lt 1810 ]; then log "hors fenetre $H"; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU occupe ${USED}MiB abandon"; exit 3; fi
log "debut GPU ${USED}MiB $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) df_tmp=$(df -BG --output=avail /tmp|tail -1)"
if [ ! -f base/config.json ]; then
  URL=$(cut -f3 manifest.tsv); log "telechargement modele"
  curl -fL --retry 3 -o model.tar.gz "$URL" || { log "curl modele ECHOUE"; exit 1; }
  mkdir -p base; tar -xzf model.tar.gz -C base || { log "extraction ECHOUEE"; exit 1; }; rm -f model.tar.gz
  if [ ! -f base/config.json ]; then SUB=$(find base -maxdepth 3 -name config.json|head -1); [ -n "$SUB" ] && mv "$(dirname "$SUB")"/* base/ 2>/dev/null; fi
fi
[ -f base/config.json ] || { log "base/config.json absent"; exit 1; }
export UV_CACHE_DIR="$ROOT/uv-cache"; mkdir -p "$UV_CACHE_DIR" out2
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d venv ] || uv venv --python 3.12 venv || exit 1
if ! venv/bin/python -c "import torch,transformers,peft,pandas,numpy,safetensors" >/dev/null 2>&1; then
  log "install deps"; uv pip install --python venv/bin/python "torch==2.15.0" transformers accelerate peft safetensors pandas numpy || exit 1
fi
venv/bin/python -m py_compile train_v2.py || { log "py_compile ECHOUE"; exit 1; }
venv/bin/python -c "import torch; print('torch',torch.__version__,'cuda',torch.cuda.is_available())" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USE_HUB_KERNELS=NO
for FOLD in ${FOLDS_LIST:-0 1 2 3 4}; do
  H=$(date +%H%M); if [ "$H" -ge 0630 ] && [ "$H" -lt 1810 ]; then log "cutoff fenetre avant fold $FOLD"; exit 1; fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${USED:-9999}" -gt 1000 ]; then log "GPU repris avant fold $FOLD (${USED}MiB) abandon bras"; exit 3; fi
  log "fold $FOLD train"
  timeout 14400 env ARM="$ARM" FOLD="$FOLD" venv/bin/python train_v2.py > "out2/${ARM}_f${FOLD}.log" 2>&1
  RC=$?; log "fold $FOLD exit $RC"; tail -n 6 "out2/${ARM}_f${FOLD}.log"
  [ $RC -eq 0 ] || exit $RC
done
log "BRAS $ARM TERMINE"; echo done > "out2/${ARM}.done"
