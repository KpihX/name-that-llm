#!/bin/bash
# Resume truncated shard 2 with 4 parallel HTTP range requests.
cd /tmp/ntl/d04run/base || exit 1
SZ=3963750816
CUR=$(stat -c %s model-00002-of-00008.safetensors)
REM=$((SZ-CUR))
CH=$((REM/4))
U='https://huggingface.co/Qwen/Qwen3-14B-Base/resolve/main/model-00002-of-00008.safetensors'
for i in 0 1 2 3; do
  S=$((CUR+i*CH)); E=$((S+CH-1))
  if [ "$i" -eq 3 ]; then E=$((SZ-1)); fi
  curl -sL --retry 5 --retry-delay 2 -r "${S}-${E}" -o "p2_$i" "$U" >/dev/null 2>&1 &
done
wait
cat p2_0 p2_1 p2_2 p2_3 >> model-00002-of-00008.safetensors
stat -c '%s %n' model-00002-of-00008.safetensors > /tmp/ntl/d04run/shard2.done
