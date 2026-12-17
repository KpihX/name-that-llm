#!/bin/bash
# Usage: ARM=x <env> bash x_watch_v2.sh  — attend GPU libre, lance chaine, re-watch si exit 3
set -u
ARM="${ARM:?}"; ROOT="${READER_ROOT:-/tmp/ntl/reader8b}"; OUTDIR="${OUTDIR:-out3}"; cd "$ROOT" || exit 1
log(){ echo "[$(date '+%F %T')] watch $ARM: $*"; }
log "demarre sur $(hostname)"
while true; do
  H=$(date +%H%M)
  if [ "$H" -ge 0400 ] && [ "$H" -lt 1810 ]; then log "cutoff 04:00 abandon"; exit 1; fi
  if [ -f "$OUTDIR/${ARM}.done" ]; then log "deja termine"; exit 0; fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${USED:-9999}" -lt 1000 ]; then
    log "GPU libre ${USED}MiB lancement chaine"
    bash x_chain_v3.sh >> "$OUTDIR/${ARM}_chain.log" 2>&1; RC=$?
    log "chaine exit $RC"
    [ $RC -eq 0 ] && exit 0
    [ $RC -ne 3 ] && exit $RC
  fi
  sleep 300
done
