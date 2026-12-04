#!/bin/bash
# Background watcher: wait until either v50 (59360654) or v51 (59365124)
# posts a public score, then print the CLI rows. The shell completion
# notification wakes the agent; no foreground polling. Local orchestration only.
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
for i in $(seq 1 360); do
  out=$(kaggle competitions submissions name-that-llm 2>&1)
  v50=$(printf '%s\n' "$out" | grep '^59360654' || true)
  v51=$(printf '%s\n' "$out" | grep '^59365124' || true)
  if printf '%s' "$v50" | grep -q COMPLETE || printf '%s' "$v51" | grep -q COMPLETE; then
    echo "SCORE POSTED after $i checks"
    printf 'v50: %s\n' "$v50"
    printf 'v51: %s\n' "$v51"
    exit 0
  fi
  sleep 30
done
echo "SCORE WATCH TIMEOUT"
exit 1
