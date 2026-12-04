#!/usr/bin/env zsh
# Combined autonomous calibration submit + ref verification for kernel v19.
# Replaces the timed-out verifier and the 1h-limited v19 watcher. CLI-only.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
LOG=tmp/65_v19_submit_and_verify.log
MARK=assets/outputs/v42_submit_verified.json
for i in $(seq 1 85); do
  ST=$(kaggle kernels status ivannkamdem/name-that-llm 2>&1 | tail -1)
  echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') check=$i status=$ST" >> "$LOG"
  case "$ST" in
    *COMPLETE*)
      if [[ ! -f assets/outputs/v42_submit_watch.json ]]; then
        OUT=$(kaggle competitions submit name-that-llm -k ivannkamdem/name-that-llm -v 19 \
          -f submission.parquet -m 'Calibration alignment check v42 - GLM segment mirrors repaired, k2 CV 0.766704' 2>&1)
        echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') SUBMIT=$OUT" >> "$LOG"
        printf '{"status":"submit_attempted","output":%s}\n' \
          "$(printf '%s' "$OUT" | tr -d '\n' | sed 's/"/\\"/g')" > assets/outputs/v42_submit_watch.json.tmp
        mv assets/outputs/v42_submit_watch.json.tmp assets/outputs/v42_submit_watch.json
      fi
      SUBS=$(kaggle competitions submissions name-that-llm 2>&1)
      NREF=$(printf '%s\n' "$SUBS" | awk '$1 ~ /^[0-9]{8}$/ {n++} END {print n+0}')
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') refs=$NREF" >> "$LOG"
      if (( NREF > 4 )); then
        NEWREF=$(printf '%s\n' "$SUBS" | awk '$1 ~ /^[0-9]{8}$/ {print $1; exit}')
        printf '{"status":"verified","ref":"%s","checked_at_utc":"%s"}\n' \
          "$NEWREF" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "$MARK.tmp"
        mv "$MARK.tmp" "$MARK"
        exit 0
      fi
      ;;
    *ERROR*)
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') KERNEL_ERROR" >> "$LOG"
      printf '{"status":"kernel_error"}\n' > "$MARK.tmp"
      mv "$MARK.tmp" "$MARK"
      exit 2
      ;;
  esac
  sleep 120
done
printf '{"status":"timeout"}\n' > "$MARK.tmp"
mv "$MARK.tmp" "$MARK"
exit 3
