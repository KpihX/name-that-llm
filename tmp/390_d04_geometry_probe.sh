#!/bin/bash
# Probe both candidate D04 layer geometries once the base24 model is ready.
# Runs on murene; each geometry writes its own cache/out via GEOM suffix.
# Picks the higher 8-row/fold probe accuracy and prints both.
set -uo pipefail
cd /tmp/ntl/d04run || exit 1
PY=/tmp/ntl/venv/bin/python
for spec in "1,3,5,7,11,15,19,23" "2,4,6,8,12,16,20,24"; do
  tag=$(echo "$spec" | tr ',' '_')
  echo "=== POOL=$spec ==="
  D04_POOL="$spec" D04_KEEP=24 D04_PROBE=1 "$PY" 380_d04_extract_gpu.py > "probe_${tag}.log" 2>&1
  grep -E "DONE|coverage|acc=|Error|Traceback" "probe_${tag}.log" | tail -10
done
