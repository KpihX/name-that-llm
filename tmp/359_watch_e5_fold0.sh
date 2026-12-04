#!/bin/bash
# Clean E5 fold-0 watcher: poll murene for the atomic OOF artifact, copy it
# locally once it lands, then stop. Single lightweight loop, no tmux, no DB churn.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 9
LOG=tmp/359_watch_e5_fold0.log
REMOTE=/tmp/ntl/out/e5large
SENTINEL=assets/outputs/e5large_f0_ready.flag
for i in $(seq 1 120); do
    if timeout 10 xssh -m murene run "test -f $REMOTE/e5large_oof_f0.npy && echo READY" 2>/dev/null | grep -q READY; then
        printf '%s FOUND fold-0 OOF, copying\n' "$(date -u +%FT%TZ)" >> "$LOG"
        timeout 20 xssh -m murene scp :$REMOTE/e5large_oof_f0.npy assets/outputs/e5large_oof_f0.npy >> "$LOG" 2>&1
        rc=$?
        printf '%s COPY_RC=%s\n' "$(date -u +%FT%TZ)" "$rc" >> "$LOG"
        test "$rc" -eq 0 && printf 'READY\n' > "$SENTINEL"
        exit 0
    fi
    printf '%s check=%s pending\n' "$(date -u +%FT%TZ)" "$i" >> "$LOG"
    sleep 30
done
printf '%s TIMEOUT no fold-0 OOF after 120 checks\n' "$(date -u +%FT%TZ)" >> "$LOG"
