#!/bin/bash
# Download missing Qwen3-14B-Base shards from hf-mirror.com with curl + resume.
# hf_xet stalled at 0 KB/s with ESTAB sockets; curl -C - with speed guards
# aborts a stalled transfer and retries, keeping partial bytes each time.
# Runs on murene only, into /tmp/ntl/d04run/base (NVMe scratch).
set -uo pipefail
cd /tmp/ntl/d04run/base || exit 1
URL='https://hf-mirror.com/Qwen/Qwen3-14B-Base/resolve/main'
SPECS=(
  "model-00002-of-00008.safetensors:3963750816"
  "model-00006-of-00008.safetensors:3963750880"
  "model-00007-of-00008.safetensors:3963750880"
  "model-00008-of-00008.safetensors:1912371880"
)
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
# Remove hf_xet .incomplete chunk files (not resumable by curl).
find . -name "*.incomplete" -delete
for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"; want="${spec##*:}"
  cur=$(stat -c %s "$name" 2>/dev/null || echo 0)
  [[ "$cur" -eq "$want" ]] && { log "SKIP $name"; continue; }
  for attempt in $(seq 1 40); do
    cur=$(stat -c %s "$name" 2>/dev/null || echo 0)
    [[ "$cur" -ge "$want" ]] && break
    log "GET $name attempt=$attempt from=$cur/$want"
    # Abort if transfer stays under 20 KB/s for 45 s; retry resumes with -C -.
    curl -sSL --retry 3 --retry-delay 2 --connect-timeout 20 \
      --speed-time 45 --speed-limit 20480 \
      -C - -o "$name" "${URL}/${name}"
  done
  cur=$(stat -c %s "$name" 2>/dev/null || echo 0)
  if [[ "$cur" -ne "$want" ]]; then log "FAIL $name $cur != $want"; exit 1; fi
  log "OK $name $cur"
done
log "ALL SHARDS READY"
ls -l model-0000*-of-00008.safetensors | awk '{print $5, $9}'
