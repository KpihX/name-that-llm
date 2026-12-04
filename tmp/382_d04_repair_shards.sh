#!/bin/bash
# Repair Qwen3-14B-Base shards on murene for the D04 extraction.
# Shard 2 is corrupt (4,001,720,736 B vs expected 3,963,750,816); shards 6-8
# are absent. Re-download each atomically with an 8-way HTTP range fan-out,
# verifying exact byte size before os.replace. Never touches the local box.
set -uo pipefail
cd /tmp/ntl/d04run/base || exit 1
BASE_URL='https://huggingface.co/Qwen/Qwen3-14B-Base/resolve/main'
# shard:expected_size
SPECS=(
  "model-00002-of-00008.safetensors:3963750816"
  "model-00006-of-00008.safetensors:3963750880"
  "model-00007-of-00008.safetensors:3963750880"
  "model-00008-of-00008.safetensors:1912371880"
)
NPARTS=8
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

fetch_one(){
  local name="$1" sz="$2" cur part szp i s e
  rm -f "${name}.part_"*
  # For shard 2, keep a verified-correct prefix if any exists, else start fresh.
  # Corrupt file is discarded entirely: its trailing bytes are invalid.
  if [[ "$name" == model-00002* ]]; then
    cur=0
  else
    cur=0
  fi
  part=$(( sz / NPARTS ))
  for i in $(seq 0 $((NPARTS-1))); do
    s=$((cur + i*part)); e=$((s+part-1))
    if [[ $i -eq $((NPARTS-1)) ]]; then e=$((sz-1)); fi
    (
      curl -sSL --retry 8 --retry-delay 2 --connect-timeout 30 \
        -r "${s}-${e}" -o "${name}.part_${i}" "${BASE_URL}/${name}" \
      && echo "part_${i} $(stat -c %s "${name}.part_${i}")" >> "${name}.partsizes"
    ) &
  done
  wait
  rm -f "${name}.partsizes"
  # Verify each part size before assembly
  for i in $(seq 0 $((NPARTS-1))); do
    s=$((cur + i*part)); e=$((s+part-1))
    if [[ $i -eq $((NPARTS-1)) ]]; then e=$((sz-1)); fi
    szp=$(stat -c %s "${name}.part_${i}" 2>/dev/null || echo 0)
    if [[ "$szp" -ne $((e-s+1)) ]]; then
      log "FAIL ${name} part ${i}: got ${szp}, want $((e-s+1))"
      return 1
    fi
  done
  cat "${name}.part_"* > "${name}.tmp"
  local total; total=$(stat -c %s "${name}.tmp")
  if [[ "$total" -ne "$sz" ]]; then
    log "FAIL ${name} assembled ${total} != ${sz}"
    rm -f "${name}.tmp"
    return 1
  fi
  mv -f "${name}.tmp" "${name}"
  rm -f "${name}.part_"*
  log "OK ${name} ${total} bytes"
  return 0
}

for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"; sz="${spec##*:}"
  cur=$(stat -c %s "$name" 2>/dev/null || echo 0)
  if [[ "$cur" -eq "$sz" ]]; then
    log "SKIP $name already ${sz}"
    continue
  fi
  log "FETCH $name cur=${cur} want=${sz}"
  if ! fetch_one "$name" "$sz"; then
    log "ERROR fetching $name"
    exit 1
  fi
done
log "ALL SHARDS REPAIRED"
ls -l model-0000*-of-00008.safetensors | awk '{print $5, $9}'
