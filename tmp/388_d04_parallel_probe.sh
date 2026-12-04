#!/bin/bash
# Probe parallel HTTP-range throughput from hf-mirror.com on murene.
# 4 concurrent curl ranges x 2 MB; prints resulting sizes. No local compute.
cd /tmp/ntl/d04run || exit 1
U="https://hf-mirror.com/Qwen/Qwen3-14B-Base/resolve/main/model-00002-of-00008.safetensors"
rm -f pt_*
for i in 0 1 2 3; do
  S=$((2000000000 + i*4000000)); E=$((S+2000000))
  curl -sSL --max-time 25 -r "${S}-${E}" -o "pt_$i" "$U" &
done
wait
echo "=== parallel range sizes ==="
ls -l pt_* 2>/dev/null | awk '{print $5}'
