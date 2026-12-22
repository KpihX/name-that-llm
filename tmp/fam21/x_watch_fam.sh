#!/bin/bash
# Watcher piste F: waits GPU free, launches chain, re-watches on exit 3.
# Hard cutoff: no launch Mon-Fri 04:00-18:10 (fold must finish before 07:45).
set -u
ARM="${ARM:?}"; FOLD="${FOLD:?}"; ROOT="${READER_ROOT:-/tmp/ntl/fam21}"; OUTDIR="${OUTDIR:-out}"; cd "$ROOT" || exit 1
log(){ echo "[$(date '+%F %T')] watch $ARM f$FOLD: $*"; }
log "demarre sur $(hostname)"
while true; do
  DOW=$(date +%u); H=$(date +%H%M)
  if [ "$DOW" -le 5 ] && [ "$H" -ge 0400 ] && [ "$H" -lt 1810 ]; then log "cutoff abandon dow=$DOW $H"; exit 1; fi
  if [ -f "$OUTDIR/${ARM}_f${FOLD}.done" ]; then log "deja termine"; exit 0; fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${USED:-9999}" -lt 1000 ]; then
    log "GPU libre ${USED}MiB lancement chaine"
    bash x_chain_fam.sh >> "$OUTDIR/${ARM}_f${FOLD}_chain.log" 2>&1; RC=$?
    log "chaine exit $RC"
    [ $RC -eq 0 ] && exit 0
    [ $RC -ne 3 ] && exit $RC
  else
    log "GPU occupe ${USED}MiB attente"
  fi
  sleep 300
done
