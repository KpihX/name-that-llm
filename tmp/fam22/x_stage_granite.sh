#!/bin/bash
# Stage granite base+venv on a free X host, then validate int8 extraction.
# Root /tmp/ntl/fam21-granite, files.txt + train.csv + validate script staged.
set -u
ROOT=/tmp/ntl/fam21-granite; cd "$ROOT" || exit 1
exec 9>"$ROOT/.stage.lock"; flock -n 9 || { echo "stage deja en cours"; exit 3; }
log(){ echo "[$(date '+%F %T')] stage-granite $*"; }
DOW=$(date +%u); H=$(date +%H%M)
if [ "$DOW" -le 5 ] && [ "$H" -ge 0600 ] && [ "$H" -lt 1810 ]; then log "hors fenetre"; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU occupe ${USED}MiB abandon"; exit 3; fi
mkdir -p base out22
while read -r f sz; do
  [ -n "$f" ] || continue
  if [ -f "base/$f" ] && [ "$(stat -c%s "base/$f")" = "$sz" ]; then log "reuse $f"; continue; fi
  log "download $f $sz"
  curl -fL --retry 5 --retry-delay 15 -C - -o "base/$f.part" \
    "https://huggingface.co/ibm-granite/granite-3.3-8b-base/resolve/main/$f" || { log "curl ECHOUE $f"; exit 3; }
  GOT=$(stat -c%s "base/$f.part")
  if [ "$GOT" != "$sz" ]; then log "taille $f got=$GOT want=$sz"; exit 3; fi
  mv "base/$f.part" "base/$f"
done < files.txt
export UV_CACHE_DIR="$ROOT/uv-cache" UV_HTTP_TIMEOUT=600; mkdir -p "$UV_CACHE_DIR"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d venv ] || uv venv --python 3.12 venv || exit 1
if ! venv/bin/python -c "import torch,transformers,pandas,numpy,safetensors" >/dev/null 2>&1; then
  log "install deps"; ok=0
  for i in 1 2 3; do uv pip install --python venv/bin/python "torch==2.15.0" transformers safetensors pandas numpy && { ok=1; break; }; log "deps tentative $i echouee"; sleep 30; done
  [ $ok -eq 1 ] || { log "deps ECHOUE"; exit 3; }
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU repris avant validate ${USED}MiB"; exit 3; fi
log "validate start"
timeout 3600 env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  venv/bin/python validate_granite_int8.py > out22/validate_granite_int8.log 2>&1
RC=$?; log "validate exit $RC"; tail -n 20 out22/validate_granite_int8.log
[ $RC -eq 0 ] && echo done > out22/validate.done
log "TERMINE rc=$RC"
