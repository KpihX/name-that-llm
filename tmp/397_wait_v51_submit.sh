#!/bin/bash
# Background watcher: wait until the v51 auto-submit marker reaches "submitted"
# (or 3 h), then print the log tail. The shell completion notification wakes the
# agent; no foreground polling. On murene? No: local orchestration only.
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
MARK=assets/outputs/v51_auto_submit_marker.json
LOG=/tmp/opencode/ntl_v51_auto_submit.log
for i in $(seq 1 360); do
  st=$(/usr/bin/python3 -c "import json;print(json.load(open('$MARK')).get('status','?'))" 2>/dev/null || echo '?')
  if [[ "$st" == "submitted" ]]; then
    echo "V51 SUBMITTED after $i checks"
    tail -20 "$LOG" 2>/dev/null
    exit 0
  fi
  sleep 30
done
echo "V51 WATCH TIMEOUT (status=$st)"
exit 1
