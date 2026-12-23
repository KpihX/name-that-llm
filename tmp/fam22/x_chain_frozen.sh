#!/bin/bash
# Piste G 2026-12-22: frozen extraction reusing staged fam21 base+venv.
# Env: ARM POOL_CSV READER_ROOT OUTDIR. Exit 3 = GPU busy (watcher retries).
set -u
ARM="${ARM:?}"; ROOT="${READER_ROOT:?}"; OUTDIR="${OUTDIR:-out22}"; cd "$ROOT" || exit 1
exec 9>"$ROOT/.chain22.lock"; flock -n 9 || { echo "chaine22 deja en cours"; exit 3; }
log(){ echo "[$(date '+%F %T')] frozen $ARM $*"; }
DOW=$(date +%u); H=$(date +%H%M)
if [ "$DOW" -le 5 ] && [ "$H" -ge 0600 ] && [ "$H" -lt 1810 ]; then log "hors fenetre/cutoff dow=$DOW $H"; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU occupe ${USED}MiB abandon"; exit 3; fi
[ -f base/config.json ] || { log "base/config.json absent"; exit 1; }
[ -x venv/bin/python ] || { log "venv absent"; exit 1; }
mkdir -p "$OUTDIR"
venv/bin/python -m py_compile extract_frozen.py || { log "py_compile ECHOUE"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU repris avant extract ${USED}MiB"; exit 3; fi
log "extract start GPU ${USED}MiB $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
timeout 3600 env ARM="$ARM" READER_ROOT="$ROOT" OUTDIR="$OUTDIR" POOL_CSV="$POOL_CSV" BS="${BS:-16}" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USE_HUB_KERNELS=NO \
  venv/bin/python extract_frozen.py > "$OUTDIR/${ARM}_frozen.log" 2>&1
RC=$?; log "extract exit $RC"; tail -n 8 "$OUTDIR/${ARM}_frozen.log"
[ $RC -eq 0 ] || exit $RC
echo done > "$OUTDIR/${ARM}_frozen.done"
log "TERMINE"
