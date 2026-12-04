#!/bin/bash
# Download Qwen3-14B-Base shard 6 (layers 27-33) needed for the e2 27-layer
# adapter. Resumable curl with anti-stall guard, on murene NVMe only.
set -uo pipefail
cd /tmp/ntl/d04run/base || exit 1
NAME=model-00006-of-00008.safetensors
WANT=3963750880
U="https://hf-mirror.com/Qwen/Qwen3-14B-Base/resolve/main/${NAME}"
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
for i in $(seq 1 40); do
  cur=$(stat -c %s "$NAME" 2>/dev/null || echo 0)
  [[ "$cur" -eq "$WANT" ]] && { log "DONE $NAME $cur"; exit 0; }
  log "attempt $i from=$cur"
  curl -sSL --connect-timeout 20 --speed-time 60 --speed-limit 10240 \
    -C - -o "$NAME" "$U"
  cur=$(stat -c %s "$NAME" 2>/dev/null || echo 0)
  log "  now $cur/$WANT"
done
log "FAILED $NAME"
