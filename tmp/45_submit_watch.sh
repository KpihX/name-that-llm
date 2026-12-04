#!/usr/bin/env zsh
# Wait for Kaggle kernel v17 to finish, then submit it autonomously (AGENTS.md §6).
# Logs every check to tmp/45_submit_watch.log and writes a final status marker.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
LOG=tmp/45_submit_watch.log
MARK=assets/outputs/calibration_submit_watch.json
for i in $(seq 1 240); do
  ST=$(kaggle kernels status ivannkamdem/name-that-llm 2>&1 | tail -1)
  echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') check=$i status=$ST" >> "$LOG"
  case "$ST" in
    *COMPLETE*)
      OUT=$(kaggle competitions submit name-that-llm -k ivannkamdem/name-that-llm -v 17 \
        -f submission.parquet -m 'Calibration alignment check - PB115 guarded OOF delta, verified k2 CV 0.766704' 2>&1)
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') SUBMIT_OUTPUT=$OUT" >> "$LOG"
      printf '{"status":"submitted","attempt":%d,"output":%s}\n' "$i" "$(printf '%s' "$OUT" | tr -d '\n' | sed 's/"/\\"/g')" > "$MARK.tmp"
      mv "$MARK.tmp" "$MARK"
      exit 0
      ;;
    *ERROR*)
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') KERNEL_ERROR abort" >> "$LOG"
      printf '{"status":"kernel_error","attempt":%d}\n' "$i" > "$MARK.tmp"
      mv "$MARK.tmp" "$MARK"
      exit 2
      ;;
  esac
  sleep 120
done
echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') TIMEOUT" >> "$LOG"
printf '{"status":"timeout"}\n' > "$MARK.tmp"
mv "$MARK.tmp" "$MARK"
exit 3
