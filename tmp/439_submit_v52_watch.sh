#!/bin/bash
# Wait for kernel v31 to finish, then submit v52 (calibration tier) with -f.
# Checks status every 60 s; submits exactly once; records ref atomically.
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
MARK=assets/outputs/v52_submit_marker.json
for i in $(seq 1 1800); do
  st=$(kaggle kernels status ivannkamdem/name-that-llm 2>&1)
  if printf '%s' "$st" | grep -q 'COMPLETE'; then
    echo "kernel COMPLETE after $i checks ($(date -u '+%Y-%m-%dT%H:%M:%SZ'))"
    rm -rf /tmp/opencode/v52_out && mkdir -p /tmp/opencode/v52_out
    kaggle kernels output ivannkamdem/name-that-llm -p /tmp/opencode/v52_out -q 2>&1 | tail -2
    if [ ! -f /tmp/opencode/v52_out/submission.parquet ]; then
      echo "ERROR: no submission.parquet in kernel output"
      exit 1
    fi
    rows=$(python3 -c "import pandas as pd;print(len(pd.read_parquet('/tmp/opencode/v52_out/submission.parquet')))" 2>/dev/null)
    echo "submission rows=$rows"
    if [ "$rows" -lt 100 ]; then
      echo "ERROR: fast-commit stub ($rows rows), refusing to submit"
      exit 1
    fi
    out=$(kaggle competitions submit name-that-llm -f /tmp/opencode/v52_out/submission.parquet -m "Calibration v52 - public V1 stage port with PB115+hybrid, k2 CV 0.761885" 2>&1)
    echo "submit output: $out"
    ref=$(printf '%s\n' "$out" | grep -oE '[0-9]{8}' | head -1)
    tmp="$MARK.tmp"
    printf '{"ref":"%s","status":"submitted","utc":"%s","output":%s}\n' \
      "$ref" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "\"$out\"" > "$tmp"
    mv "$tmp" "$MARK"
    exit 0
  fi
  if printf '%s' "$st" | grep -q 'ERROR'; then
    echo "kernel ERROR: $st"
    exit 1
  fi
  sleep 60
done
echo "SUBMIT WATCH TIMEOUT"
exit 1
