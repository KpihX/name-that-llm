#!/usr/bin/env zsh
# Poll Kaggle ref 59268396 until scored; write an atomic status marker.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
L=tmp/70_score_watch.log
M=assets/outputs/ref_59268396_score.json
for i in $(seq 1 85); do
  S=$(kaggle competitions submissions name-that-llm 2>&1 | awk '$1=="59268396" {print $4, $5}')
  echo "$(date -u '+%FT%TZ') check=$i $S" >> "$L"
  if [[ "$S" == *COMPLETE* ]]; then
    printf '{"status":"scored","raw":"%s","checked_at_utc":"%s"}\n' "$S" "$(date -u '+%FT%TZ')" > "$M.tmp"
    mv "$M.tmp" "$M"
    exit 0
  fi
  sleep 120
done
printf '{"status":"timeout"}\n' > "$M.tmp"
mv "$M.tmp" "$M"
exit 3
