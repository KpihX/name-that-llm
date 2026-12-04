#!/bin/bash
# Watch the two live fold-0 pilots (DeBERTa on roussette, RoBERTa on murene),
# copy each OOF atomically when it lands, then stop. Native shell, no tmux, no DB churn.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 9
LOG=tmp/361_watch_live_pilots.log
DB=/tmp/ntl/out/fullpool_deberta
DM=/tmp/ntl/out/roberta
for i in $(seq 1 240); do
  for spec in "roussette:$DB/deberta_pool_oof_f0.npy:fullpool_deberta_oof_f0.npy" "murene:$DM/mbert_large_oof_f0.npy:roberta_oof_f0.npy"; do
    host=${spec%%:*}; rest=${spec#*:}; remote=${rest%%:*}; local=${rest##*:}
    if timeout 10 xssh -m $host run "test -f $remote && echo READY" 2>/dev/null | grep -q READY; then
      printf '%s FOUND %s:%s\n' "$(date -u +%FT%TZ)" "$host" "$remote" >> "$LOG"
      timeout 20 xssh -m $host scp :$remote assets/outputs/$local >> "$LOG" 2>&1
      printf '%s COPY %s rc=%s\n' "$(date -u +%FT%TZ)" "$local" "$?" >> "$LOG"
    fi
  done
  if test $(ls assets/outputs/fullpool_deberta_oof_f0.npy assets/outputs/roberta_oof_f0.npy 2>/dev/null | wc -l) -ge 2; then exit 0; fi
  printf '%s check=%s pending\n' "$(date -u +%FT%TZ)" "$i" >> "$LOG"
  sleep 60
done
printf '%s TIMEOUT\n' "$(date -u +%FT%TZ)" >> "$LOG"
