#!/usr/bin/env zsh
# Autonomous calibration submit for kernel version 18 (v41 deployable PB-115).
# Waits for COMPLETE, then submits with the exact known-good kernel CLI form.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
LOG=tmp/62_submit_watch_v18.log
MARK=assets/outputs/v41_submit_watch.json
for i in $(seq 1 240); do
  ST=$(kaggle kernels status ivannkamdem/name-that-llm 2>&1 | tail -1)
  echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') check=$i status=$ST" >> "$LOG"
  case "$ST" in
    *COMPLETE*)
      OUT=$(kaggle competitions submit name-that-llm -k ivannkamdem/name-that-llm -v 18 \
        -f submission.parquet -m 'Calibration alignment check v41 - PB115 deployable head, k2 CV 0.766704' 2>&1)
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') SUBMIT_OUTPUT=$OUT" >> "$LOG"
      printf '{"status":"submit_attempted","attempt":%d,"output":%s}\n' "$i" \
        "$(printf '%s' "$OUT" | tr -d '\n' | sed 's/"/\\"/g')" > "$MARK.tmp"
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
