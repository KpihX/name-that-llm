#!/usr/bin/env bash
# Wait for exp449 remote OOF artifacts on requin, then run the collector.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
for i in $(seq 1 90); do
  ST=$(xssh -m requin run 'test -s /tmp/ntl/449/out/449_center_logits.npy && echo READY' 2>&1 | grep -c READY || true)
  echo "$(date -u +%FT%TZ) 449 ready=$ST"
  if [ "$ST" -ge 1 ]; then
    .venv/bin/python tmp/449_collect.py 2>&1 | tail -30
    break
  fi
  sleep 180
done
