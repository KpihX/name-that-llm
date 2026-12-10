#!/bin/bash
# Deploy + run the grouping simulation on an X machine (CPU only).
# Retries the SSH gateway (allemagne) every ~3 min until 07:28 CET 2026-12-11
# (night window 2026-12-10 18:15 -> 2026-12-11 07:30).
# On success: picks atlas/ablette/traquet with the deployed repo, else builds
# a minimal /tmp/ntl-night/sim layout by scp'ing the needed files from this VM,
# finds a python with sklearn (or creates a venv), launches the sim with nohup,
# waits for SIM-DONE (or 07:28), fetches the metrics + report back and prints them.
# No commit, no Kaggle call, no GPU. All compute happens on the X machine.
set -u
KEY=~/.ssh/muse-x
SSH="ssh -o ConnectTimeout=12 -o BatchMode=yes -i $KEY"
SCP="scp -o ConnectTimeout=20 -o BatchMode=yes -i $KEY"
SIM_LOCAL=~/workspace/hackathon-llm/repo-nimda/tmp/night_grouping_sim.py
OUT_LOCAL=~/workspace/hackathon-llm/repo-nimda/tmp/grouping_sim_fetched
DEADLINE=$(date -d "2026-12-11 07:28 CET" +%s 2>/dev/null || echo $(( $(date +%s) + 600 )))
log(){ echo "[$(date +%H:%M:%S)] $*"; }

log "deploy loop start, deadline $(date -d @$DEADLINE +%H:%M:%S 2>/dev/null || date -d @$DEADLINE)"

# ---- 1. retry gateway until deadline ----
GW_OK=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if timeout 20 $SSH allemagne.polytechnique.fr 'echo GW-OK' 2>/dev/null | grep -q GW-OK; then
    GW_OK=1; log "gateway allemagne OK"; break
  fi
  log "gateway still down, retry in 180s"
  sleep 180
done
if [ "$GW_OK" -ne 1 ]; then
  log "RESULT: SSH still down at 07:28. Script ready for tonight 18:15: $SIM_LOCAL"
  log "Deploy tonight: scp script to /tmp/ntl-night/ on an X machine and run:"
  log "  python night_grouping_sim.py --repo /tmp/ntl-night/repo --out /tmp/ntl-night/grouping_sim"
  exit 2
fi

# ---- 2. pick target machine ----
TARGET=""; REPO=""
for h in atlas ablette traquet; do
  for base in /tmp/ntl-night/repo /tmp/ntl/repo; do
    if timeout 20 $SSH "$h.polytechnique.fr" "test -f $base/assets/outputs/night_clean_plus3_oof.npy && echo HAS-REPO" 2>/dev/null | grep -q HAS-REPO; then
      TARGET="$h.polytechnique.fr"; REPO="$base"; log "target $TARGET repo $REPO"; break 2
    fi
  done
done
if [ -z "$TARGET" ]; then
  for h in atlas ablette traquet; do
    if timeout 20 $SSH "$h.polytechnique.fr" 'echo ALIVE' 2>/dev/null | grep -q ALIVE; then
      TARGET="$h.polytechnique.fr"; log "target $TARGET (no deployed repo, will scp minimal data)"; break
    fi
  done
fi
if [ -z "$TARGET" ]; then log "RESULT: gateway up but no target machine reachable"; exit 3; fi

# ---- 3. stage script + data ----
$SCP "$SIM_LOCAL" "$TARGET:/tmp/ntl-night/night_grouping_sim.py" || { log "scp script failed"; exit 4; }
if [ -z "$REPO" ]; then
  REPO=/tmp/ntl-night/sim
  $SSH "$TARGET" "mkdir -p $REPO/assets/outputs" || exit 4
  WS=~/workspace/hackathon-llm
  $SCP "$WS/resources/name-that-llm/train.csv" "$TARGET:$REPO/train.csv" || exit 4
  for f in lora_fivefold_center_oof.npy lora_s7_center_oof.npy lora_utkarsh_oof.npy \
           lora_dariush_oof.npy lora_tokattn_debl23_oof.npy lora_fivefold_plain_oof.npy \
           lora_s7_plain_oof.npy 421_centered_oof.npy 434_centered_oof.npy \
           421_uncentered_oof.npy 434_uncentered_oof.npy pb115_oof_logits.npy \
           night_clean_tfidf_oof.npy night_clean_plus3_oof.npy; do
    $SCP "$WS/repo-nimda/assets/outputs/$f" "$TARGET:$REPO/assets/outputs/$f" || { log "scp $f failed"; exit 4; }
  done
  log "minimal data staged at $REPO"
fi

# ---- 4. find python with sklearn, or create venv ----
PY=""
for cand in /tmp/ntl-night/venv/bin/python /tmp/ntl-night/repo/.venv/bin/python \
            /tmp/ntl-night/venv-sim/bin/python python3.12 python3; do
  if timeout 30 $SSH "$TARGET" "$cand -c 'import sklearn, numpy, pandas, scipy' 2>/dev/null"; then
    PY="$cand"; log "python: $PY"; break
  fi
done
if [ -z "$PY" ]; then
  log "no sklearn python found, creating venv /tmp/ntl-night/venv-sim"
  if timeout 300 $SSH "$TARGET" "python3.12 -m venv /tmp/ntl-night/venv-sim 2>/dev/null && /tmp/ntl-night/venv-sim/bin/pip install -q scikit-learn pandas numpy scipy 2>&1 | tail -2"; then
    PY=/tmp/ntl-night/venv-sim/bin/python; log "venv created: $PY"
  else
    log "RESULT: could not provision a python with sklearn on $TARGET"; exit 5
  fi
fi

# ---- 5. launch (nohup) and wait for SIM-DONE or deadline ----
$SSH "$TARGET" "mkdir -p /tmp/ntl-night/grouping_sim && nohup $PY /tmp/ntl-night/night_grouping_sim.py --repo $REPO --out /tmp/ntl-night/grouping_sim > /tmp/ntl-night/grouping_sim.log 2>&1 & echo started pid \$!" 2>&1 | tail -1
log "sim launched on $TARGET, log /tmp/ntl-night/grouping_sim.log"
DONE=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if timeout 20 $SSH "$TARGET" "grep -q SIM-DONE /tmp/ntl-night/grouping_sim.log" 2>/dev/null; then DONE=1; break; fi
  sleep 30
done
$SSH "$TARGET" "tail -5 /tmp/ntl-night/grouping_sim.log" 2>/dev/null
if [ "$DONE" -eq 1 ]; then
  mkdir -p "$OUT_LOCAL"
  $SCP -r "$TARGET:/tmp/ntl-night/grouping_sim/*" "$OUT_LOCAL/" 2>/dev/null
  log "RESULT: SIM-DONE on $TARGET. Metrics:"
  cat "$OUT_LOCAL/grouping_sim_metrics.json" 2>/dev/null || $SSH "$TARGET" "cat /tmp/ntl-night/grouping_sim/grouping_sim_metrics.json" 2>/dev/null
  log "Report: $OUT_LOCAL/night_grouping_sim_report.md"
  exit 0
else
  log "RESULT: 07:28 reached, sim still running on $TARGET (log /tmp/ntl-night/grouping_sim.log). 07:30 close job can collect /tmp/ntl-night/grouping_sim/."
  exit 6
fi
