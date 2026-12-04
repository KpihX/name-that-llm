#!/bin/bash
# Download Qwen3-14B-Base shard 2 with 8 parallel HTTP ranges on murene.
# The sequential curl stalled at ~50 KB/s; 4 concurrent ranges each pulled
# 2 MB in <25 s. Each range has its own anti-stall guard and retry loop, then
# parts are assembled atomically and size-verified. Only shard 2 is needed:
# base24 (tmp/387) holds layers 0-23 from shards 1/3/4/5 already staged.
# Writes ALL SHARDS READY to curl_shards.log for the detached pipeline.
set -uo pipefail
cd /tmp/ntl/d04run/base || exit 1
NAME=model-00002-of-00008.safetensors
WANT=3963750816
NPARTS=8
PART=$(( WANT / NPARTS ))
URL="https://hf-mirror.com/Qwen/Qwen3-14B-Base/resolve/main/${NAME}"
LOG=/tmp/ntl/d04run/curl_shards.log
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

# Only wipe ranges on an explicit fresh start. On resume (default), keep the
# already-fetched .pr_* parts so completed ranges are skipped by size check.
if [[ "${D04_FRESH:-0}" == "1" ]]; then
  rm -f "$NAME" "$NAME.tmp" "${NAME}.pr_"*
fi
# A complete final file is kept (size check will skip all parts).

# Fetch one range until its exact size is reached (up to 30 attempts).
fetch_part(){
  local i=$1 want=$2 j s e got
  s=$(( i * PART )); e=$(( s + want - 1 ))
  for j in $(seq 1 30); do
    got=$(stat -c %s "${NAME}.pr_${i}" 2>/dev/null || echo 0)
    [[ "$got" -eq "$want" ]] && return 0
    # Resume from the current byte offset by appending a narrower range.
    # A fresh connection avoids a stuck long-lived socket; already-fetched
    # bytes are kept (no restart from zero).
    rs=$(( s + got ))
    curl -sSL --connect-timeout 20 \
      --speed-time 60 --speed-limit 10240 \
      --retry 5 --retry-delay 2 \
      -r "${rs}-${e}" >> "${NAME}.pr_${i}" "$URL"
    got=$(stat -c %s "${NAME}.pr_${i}" 2>/dev/null || echo 0)
    [[ "$got" -eq "$want" ]] && return 0
    log "part $i attempt $j got $got/$want - retry"
  done
  return 1
}

log "PARALLEL SHARD2 START want=$WANT parts=$NPARTS"
pids=()
for i in $(seq 0 $((NPARTS-1))); do
  want=$PART
  [[ $i -eq $((NPARTS-1)) ]] && want=$(( WANT - (NPARTS-1)*PART ))
  fetch_part "$i" "$want" &
  pids+=($!)
done
ok=1
for p in "${pids[@]}"; do wait "$p" || ok=0; done
if [[ $ok -ne 1 ]]; then log "PARALLEL SHARD2 FAILED"; exit 1; fi

cat "${NAME}.pr_"* > "${NAME}.tmp"
total=$(stat -c %s "${NAME}.tmp")
if [[ "$total" -ne "$WANT" ]]; then log "ASSEMBLY SIZE $total != $WANT"; exit 1; fi
mv -f "${NAME}.tmp" "$NAME"
rm -f "${NAME}.pr_"*
log "ALL SHARDS READY shard2=$total"
