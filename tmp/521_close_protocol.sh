#!/usr/bin/env bash
# Deterministic at-close protocol for the dynamic loop.
# Run ONLY when scripts/check_window.py reports is_open=false (scheduler on_close).
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
echo "=== TIME / WINDOW ==="
date -u '+%Y-%m-%d %H:%M:%S UTC'
OMP_NUM_THREADS=1 .venv/bin/python scripts/check_window.py

echo "=== LIVE TOP-3 (final snapshot) ==="
env -u SSL_CERT_FILE -u REQUESTS_CA_BUNDLE -u CURL_CA_BUNDLE -u HTTPS_PROXY \
    -u HTTP_PROXY -u https_proxy -u http_proxy -u ALL_PROXY \
    OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_target.py

echo "=== PENDING SUBMISSION REFS (final status) ==="
env -u SSL_CERT_FILE -u REQUESTS_CA_BUNDLE -u CURL_CA_BUNDLE -u HTTPS_PROXY \
    -u HTTP_PROXY -u https_proxy -u http_proxy -u ALL_PROXY \
    kaggle competitions submissions name-that-llm | head -8

echo "=== WATCHERS STILL ALIVE (terminated below, at close only) ==="
# Cover every watcher/auto-submit spawned during this dynamic loop (v50/v51).
# Exclude this script itself so the close protocol never kills its own shell.
WATCH_PIDS=$(ps -eo pid,cmd | grep -E 'tmp/(396_v51_auto_submit|397_wait_v51_submit|398_wait_any_score|580_v50_score_watch|577_v50_auto_submit|392_d04_watch_gate)\.py|bash tmp/(397_wait_v51_submit|398_wait_any_score|392_d04_watch_gate)\.sh|418_watch|480_pending|438_v44|507_watch|finalize|submit_watch' | grep -v grep | grep -v '521_close_protocol' | awk '{print $1}')
if [ -n "$WATCH_PIDS" ]; then
  echo "terminating: $WATCH_PIDS"
  kill $WATCH_PIDS 2>/dev/null || true
else
  echo "none"
fi

echo "=== REMOTE GPU on NTL hosts (must be 0 MB / 0 NTL compute apps) ==="
# Other hosts may carry unrelated jobs (e.g. bmuon.train) - they are not NTL state.
VRAM_CLEAN=true
for h in saumon lotte; do
  echo -n "$h: "
  OUT_GPU=$(xssh -m "$h" run 'nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | head -3' 2>&1 | tail -3 | tr '\n' ' ')
  echo "$OUT_GPU"
  if echo "$OUT_GPU" | grep -Eq '[0-9]+ MiB'; then
    VRAM_CLEAN=false
  fi
done
echo "VRAM_CLEAN=$VRAM_CLEAN"

echo "=== LEDGER ==="
OMP_NUM_THREADS=1 .venv/bin/python - << 'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')
import preflight_kaggle as pf
rows, _ = pf.parse_ledger(Path('docs/SUBMISSIONS.md').read_text())
print('BASELINE rows:', sum(1 for r in rows if r['status'] == 'baseline'))
for r in rows[-8:]:
    print(r['version'], r['status'], 'cv=' + r['cv_score'], 'lb=' + r['lb_score'], 'ref=' + r['ref'])
PY

echo "=== VERIFICATION ==="
make check
uv run ruff check scripts tests
make smoke-scripts
opencode-task doctor
echo "=== FINAL COMMIT (live snapshot refreshed by this protocol) ==="
if [ -n "$(git status --porcelain)" ]; then
  git add -A
  git -c user.name="KpihX" -c user.email="kapoivha@gmail.com" commit -q -m "Final DSI close: refreshed authoritative live state snapshot" || true
else
  echo "tree already clean"
fi
echo "git status lines: $(git status --porcelain | wc -l)"
echo "=== CLOSE PROTOCOL COMPLETE: $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
