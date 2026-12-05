#!/bin/bash
# Long-horizon score watcher: covers the remaining ~53 h DSI window (6400 checks x 30 s).
# Wakes the agent exactly once when either pending calibration posts a public score;
# the 30-min automations continue updating markers independently. Local orchestration only.
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
for i in $(seq 1 6400); do
  out=$(kaggle competitions submissions name-that-llm 2>&1)
  v50=$(printf '%s\n' "$out" | grep '^59360654' || true)
  v51=$(printf '%s\n' "$out" | grep '^59365124' || true)
  if printf '%s' "$v50" | grep -q COMPLETE || printf '%s' "$v51" | grep -q COMPLETE; then
    echo "SCORE POSTED after $i checks ($(date -u '+%Y-%m-%dT%H:%M:%SZ'))"
    printf 'v50: %s\n' "$v50"
    printf 'v51: %s\n' "$v51"
    exit 0
  fi
  sleep 30
done
echo "SCORE WATCH TIMEOUT"
exit 1
