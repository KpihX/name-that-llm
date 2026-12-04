#!/usr/bin/env bash
# One-shot watcher: wait for the remote atomic fold0 meta, then collect locally.
# Launched once in the background; the harness returns control on completion.
set -euo pipefail
ROOT=/home/kpihx/Labs/Pro/Kaggle/name-that-llm
SENT=/tmp/ntl/ml512/out/ml512_f0_meta.json
echo "$(date -u +%FT%TZ) watcher start (PID $$)" | tee -a "$ROOT/tmp/350_watch.log"
# xssh run always returns 0 locally even when the remote command fails, so test
# on the printed text instead of the wrapper exit code.
sentinel_present() {
  xssh -m barbeau run "ls -l $SENT 2>&1" 2>/dev/null | grep -q '^-rw'
}
for i in $(seq 1 420); do
  if sentinel_present; then
    echo "$(date -u +%FT%TZ) sentinel present after $i checks" | tee -a "$ROOT/tmp/350_watch.log"
    break
  fi
  sleep 10
done
if ! sentinel_present; then
  echo "$(date -u +%FT%TZ) TIMEOUT waiting for sentinel" | tee -a "$ROOT/tmp/350_watch.log"
  exit 1
fi
xssh -m barbeau scp :/tmp/ntl/ml512/out/ml512_oof_f0.npy "$ROOT/assets/outputs/ml512_fold0_oof.npy"
xssh -m barbeau scp :/tmp/ntl/ml512/out/ml512_f0_meta.json "$ROOT/tmp/350_remote_f0_meta.json"
xssh -m barbeau scp :/tmp/ntl/ml512/out/ml512_truncation_audit_f0.json "$ROOT/assets/outputs/ml512_truncation_audit.json"
xssh -m barbeau run 'tail -25 /tmp/ntl/ml512/out/run_f0.log' | tee -a "$ROOT/tmp/350_remote_tail.log"
cd "$ROOT"
.venv/bin/python tmp/350_collect_ml512.py | tee "$ROOT/tmp/350_collect.log"
echo "$(date -u +%FT%TZ) watcher done" | tee -a "$ROOT/tmp/350_watch.log"
