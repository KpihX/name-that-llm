#!/usr/bin/env zsh
# Verify the autonomous calibration submit produced a REAL Kaggle ref.
# If the marker says submitted but no new ref exists, retry the exact CLI form.
# Runs CLI-only; no local compute, no question tool.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
LOG=tmp/46_verify_submit.log
MARK=assets/outputs/calibration_submit_watch.json
DONE=assets/outputs/calibration_submit_verified.json
for i in $(seq 1 120); do
  if [[ -f "$MARK" ]]; then
    ST=$(OMP_NUM_THREADS=1 .venv/bin/python -c "import json;print(json.load(open('$MARK'))['status'])" 2>/dev/null)
    echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') marker_status=$ST" >> "$LOG"
    if [[ "$ST" == "submitted" ]]; then
      SUBS=$(kaggle competitions submissions name-that-llm 2>&1)
      # CLI table prefixes rows with spaces: match the ref as the FIRST token
      # after optional whitespace, not at column 0.
      NREF=$(printf '%s\n' "$SUBS" | awk '$1 ~ /^[0-9]{8}$/ {n++} END {print n+0}')
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') submission_rows=$NREF" >> "$LOG"
      if (( NREF > 4 )); then
        NEWREF=$(printf '%s\n' "$SUBS" | awk '$1 ~ /^[0-9]{8}$/ {print $1; exit}')
        printf '{"status":"verified","ref":"%s","checked_at_utc":"%s"}\n' \
          "$NEWREF" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "$DONE.tmp"
        mv "$DONE.tmp" "$DONE"
        exit 0
      fi
      # No new ref: retry once per cycle with the exact known-good command form.
      OUT=$(kaggle competitions submit name-that-llm -k ivannkamdem/name-that-llm -v 17 \
        -f submission.parquet -m 'Calibration alignment check - PB115 guarded OOF delta, verified k2 CV 0.766704' 2>&1)
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') RETRY=$OUT" >> "$LOG"
    fi
  fi
  sleep 120
done
printf '{"status":"timeout"}\n' > "$DONE.tmp"
mv "$DONE.tmp" "$DONE"
exit 3
