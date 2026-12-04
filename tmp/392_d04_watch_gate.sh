#!/bin/bash
# Wait for the D04 OOF to land on murene, fetch it, then run the full gate
# chain. Research-only: never promotes to BASELINE. Runs as a background task;
# completion notification drives the agent, no manual polling.
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
HOST=murene.polytechnique.fr
REMOTE=/tmp/ntl/d04run/out/cedricyux_v33_oof.npy
LOCAL=assets/outputs/cedricyux_v33_oof.npy
LOG=/tmp/opencode/ntl_d04_watch_gate.log
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

: > "$LOG"
log "WATCH START"
for i in $(seq 1 120); do
  sz=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "stat -c %s $REMOTE 2>/dev/null || echo 0")
  if [[ "$sz" -eq 388784 ]]; then
    log "OOF READY ($sz bytes) after $i checks"
    break
  fi
  sleep 30
done
sz=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "stat -c %s $REMOTE 2>/dev/null || echo 0")
if [[ "$sz" -ne 388784 ]]; then
  log "TIMEOUT waiting for OOF (last size=$sz)"; exit 1
fi

scp -o BatchMode=yes "$HOST:$REMOTE" "$LOCAL.tmp" && mv -f "$LOCAL.tmp" "$LOCAL"
log "OOF FETCHED"
bash tmp/385_d04_gate.sh >> "$LOG" 2>&1
rc=$?
log "GATE DONE rc=$rc"
tail -30 "$LOG"
