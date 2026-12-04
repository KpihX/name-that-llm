#!/bin/bash
# Watch the two live fold-0 pilots; correct remote OOF names.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 9
LOG=tmp/362_watch_live_pilots.log
watch_one() {
  local host="$1" remote="$2" local="$3"
  if timeout 10 xssh -m "$host" run "test -f $remote && echo READY" 2>/dev/null | grep -q READY; then
    printf '%s FOUND %s:%s\n' "$(date -u +%FT%TZ)" "$host" "$remote" >> "$LOG"
    timeout 20 xssh -m "$host" scp :"$remote" "assets/outputs/$local" >> "$LOG" 2>&1
    printf '%s COPY %s rc=%s\n' "$(date -u +%FT%TZ)" "$local" "$?" >> "$LOG"
  fi
}
for i in $(seq 1 240); do
  watch_one roussette /tmp/ntl/out/fullpool_deberta/fullpool_deberta_oof_f0.npy fullpool_deberta_oof_f0.npy
  watch_one murene /tmp/ntl/out/roberta/mbert_large_oof_f0.npy roberta_oof_f0.npy
  n=$(ls assets/outputs/fullpool_deberta_oof_f0.npy assets/outputs/roberta_oof_f0.npy 2>/dev/null | wc -l)
  if test "$n" -ge 2; then printf '%s BOTH_LANDED\n' "$(date -u +%FT%TZ)" >> "$LOG"; exit 0; fi
  sleep 60
done
printf '%s TIMEOUT\n' "$(date -u +%FT%TZ)" >> "$LOG"
