#!/usr/bin/env bash
# Phase B — reproduction APEX v8 sur machine X (à lancer APRÈS la fin de la phase A).
# Tourne DÉTACHÉ sur la machine X (nohup), survit à un redémarrage de la VM.
# Usage (depuis la VM, une machine à la fois) :
#   rsync repo (sans .git) + compétition CSVs -> /tmp/ntl-repro-v8/repo + /Data/ntl-repro-v8/kaggle/input/competitions/name-that-llm/
#   scp x_run_v8.sh -> /tmp/ntl-repro-v8/
#   ssh <host> 'cd /tmp/ntl-repro-v8 && nohup setsid bash x_run_v8.sh > run_v8_setup.log 2>&1 < /dev/null & echo "RUNNER-PID $!"'
# Pré-requis : phase A terminée sur CETTE machine (fetch-progress.json + fetch-progress-repro-v8-manifest-perfile.json
#   avec __total__ done). Sinon le script s'arrête sans rien lancer.
# Le notebook est converti par nbconvert et les 3 préfixes /kaggle/input, /kaggle/working, /kaggle/temp
# sont réécrits vers les arbres locaux (/Data/... pour l'input, /tmp/... pour working/temp).
# Lancement gardé : timeout 39600 s (11 h), kill dur à 07:00 (fenêtre ferme 07:45, propre à 07:30).
set -u
BASE="/Data/ntl-repro-v8"
WORK="/tmp/ntl-repro-v8"
IN="$BASE/kaggle/input"
REPO="$WORK/repo"
NB="$REPO/nbs/Name_That_LLM.ipynb"
LOG="$WORK/run_v8_setup.log"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

# ---------- 0. Fenêtre DSI ----------
python3 "$REPO/scripts/check_window.py" >>"$LOG" 2>&1 || { log "FENÊTRE DSI FERMÉE — abandon"; exit 1; }

# ---------- 1. Phase A terminée ? ----------
for pf in "$BASE/fetch-progress.json" "$BASE/fetch-progress-repro-v8-manifest-perfile.json"; do
  if [ ! -f "$pf" ]; then log "MANQUANT: $pf — phase A incomplète, abandon"; exit 1; fi
  if ! python3 - "$pf" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
t = d.get("__total__", {})
sys.exit(0 if t.get("status") == "done" else 1)
PY
  then log "Phase A non terminée selon $pf — abandon"; exit 1; fi
done
log "Phase A terminée (2 passes) — vérifiée."

# Données compétition (train/test/sample) attendues par le notebook sous
# /kaggle/input/competitions/name-that-llm/ (ou /kaggle/input/name-that-llm/).
if [ ! -f "$IN/competitions/name-that-llm/train.csv" ]; then
  log "MANQUANT: $IN/competitions/name-that-llm/train.csv — rsync la compétition d'abord, abandon"; exit 1
fi

# ---------- 2. venv torch GPU (recette validée nuit 09/12 : uv + cu121, python 3.12) ----------
if [ ! -d "$WORK/venv" ]; then
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  uv venv --python 3.12 "$WORK/venv"
  uv pip install --python "$WORK/venv/bin/python" torch --index-url https://download.pytorch.org/whl/cu121
  uv pip install --python "$WORK/venv/bin/python" nbconvert jupyter scikit-learn pandas numpy scipy transformers accelerate peft bitsandbytes safetensors
  log "venv créée"
else
  log "venv déjà présente"
fi
export PATH="$WORK/venv/bin:$PATH"

# ---------- 3. Conversion notebook + réécriture des 3 préfixes /kaggle ----------
mkdir -p "$WORK/working" "$WORK/temp"
jupyter nbconvert --to script "$NB" --output-dir "$WORK" --output run_v8 >>"$LOG" 2>&1 || { log "nbconvert ÉCHOUÉ"; exit 1; }
sed -i "s#/kaggle/input#$IN#g; s#/kaggle/working#$WORK/working#g; s#/kaggle/temp#$WORK/temp#g" "$WORK/run_v8.py"
if grep -q "/kaggle/" "$WORK/run_v8.py"; then
  log "ATTENTION: références /kaggle restantes:"; grep -n "/kaggle/" "$WORK/run_v8.py" | head -5 | tee -a "$LOG"
else
  log "Aucune référence /kaggle restante dans run_v8.py"
fi
grep -c "$WORK/working" "$WORK/run_v8.py" | xargs -I{} log "références working réécrites: {}"

# ---------- 4. Lancement détaché ----------
if pgrep -f "run_v8.py" >/dev/null 2>&1; then
  log "run_v8.py déjà en cours — pas de relance"; exit 0
fi
nohup bash -c "timeout 39600 $WORK/venv/bin/python $WORK/run_v8.py" \
  > "$WORK/run_v8.log" 2>&1 < /dev/null &
echo "RUN-PID $!" | tee -a "$LOG"
log "Run v8 lancé — suivi : tail -f $WORK/run_v8.log"
log "Critère repro : BA groupée par prompt (OOF train) ≈ 0,751648 (CV ledger v8) ± 0,01."
log "Le LB 0,696 ne se re-vérifie QUE par push+submit Kaggle ensuite (hors ce script)."
