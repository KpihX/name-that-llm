#!/bin/bash
# Long-horizon score watcher for a SINGLE pending submission ref.
# Wakes the agent exactly once when the given ref posts a public score.
# Parameterized by ref so a scored ref never re-triggers the watcher (v50 bug fix).
# The 30-min score automations continue updating markers independently.
# Local orchestration only; covers up to ~53 h (6400 checks x 30 s).
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
REF="${1:-59365124}"
for i in $(seq 1 6400); do
  out=$(kaggle competitions submissions name-that-llm 2>&1)
  row=$(printf '%s\n' "$out" | grep "^${REF}" || true)
  if printf '%s' "$row" | grep -q COMPLETE; then
    echo "SCORE POSTED after $i checks ($(date -u '+%Y-%m-%dT%H:%M:%SZ'))"
    printf 'ref %s: %s\n' "$REF" "$row"
    exit 0
  fi
  sleep 30
done
echo "SCORE WATCH TIMEOUT ref=${REF}"
exit 1
