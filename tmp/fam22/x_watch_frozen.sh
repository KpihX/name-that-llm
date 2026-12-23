#!/bin/bash
# Watcher piste G: waits GPU free, launches frozen chain, re-watches on exit 3.
# Hard cutoff: no launch Mon-Fri 04:00-18:10.
set -u
ARM="${ARM:?}"; ROOT="${READER_ROOT:?}"; OUTDIR="${OUTDIR:-out22}"; cd "$ROOT" || exit 1
log(){ echo "[$(date '+%F %T')] watch frozen $ARM: $*"; }
log "demarre sur $(hostname)"
while true; do
  DOW=$(date +%u); H=$(date +%H%M)
  if [ "$DOW" -le 5 ] && [ "$H" -ge 0400 ] && [ "$H" -lt 1810 ]; then log "cutoff abandon dow=$DOW $H"; exit 1; fi
  if [ -f "$OUTDIR/${ARM}_frozen.done" ]; then log "deja termine"; exit 0; fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${USED:-9999}" -lt 1000 ]; then
    log "GPU libre ${USED}MiB lancement chaine"
    bash x_chain_frozen.sh >> "$OUTDIR/${ARM}_frozen_chain.log" 2>&1; RC=$?
    log "chaine exit $RC"
    [ $RC -eq 0 ] && exit 0
    [ $RC -ne 3 ] && exit $RC
  else
    log "GPU occupe ${USED}MiB attente"
  fi
  sleep 300
done
