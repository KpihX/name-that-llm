#!/bin/bash
# Morning close 2026-12-17: sequential check + collect. Usage: collect_v3_close.sh host:root ...
set -u
cd ~/workspace/hackathon-llm || exit 1
for spec in "$@"; do
  h="${spec%%:*}"; root="${spec##*:}"
  echo "=== $h ($root) ==="
  mkdir -p "reader-v3-out/$h"
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=8 "$h.polytechnique.fr" "
    pkill -f '[t]rain_v3.py' 2>/dev/null; pkill -f '[x]_watch_v3.sh' 2>/dev/null; pkill -f '[x]_chain_v3.sh' 2>/dev/null
    echo \"gpu: \$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)\"
    ps -u \"\$USER\" -o pid,etime,cmd | grep -E 'train_v3|x_watch_v3|x_chain_v3|hgb_nested|gate_reader' | grep -v grep || echo 'procs: none'
    ls /tmp/ntl/$root/out3 2>/dev/null | grep -vE 'features|adapter' | tr '\n' ' '; echo
    grep -hE 'held_acc=|TERMINE|cutoff|abandon' /tmp/ntl/$root/out3/*_f*.log /tmp/ntl/$root/out3/*_chain.log /tmp/ntl/$root/out3/*_watch.log 2>/dev/null | grep -v DONE | tail -10
    ls -lt /tmp/ntl/gate16/hgb16_out 2>/dev/null | head -4
  " 2>/dev/null || echo "SSH FAILED $h"
  timeout 45 scp -q -o BatchMode=yes -o ConnectTimeout=8 \
    "$h.polytechnique.fr:/tmp/ntl/$root/out3/*.log" \
    "$h.polytechnique.fr:/tmp/ntl/$root/out3/*_meta.json" \
    "$h.polytechnique.fr:/tmp/ntl/$root/out3/*_logits.npy" \
    "$h.polytechnique.fr:/tmp/ntl/$root/out3/*.done" \
    "reader-v3-out/$h/" 2>/dev/null
  echo "collected: $(ls reader-v3-out/$h 2>/dev/null | wc -l) files"
done
