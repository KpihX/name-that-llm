#!/usr/bin/env zsh
# 130 - Orchestrate remaining pipeline without polling: wait for each artifact, then chain.
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
PY=.venv/bin/python

echo "[$(date -u)] ORCHESTRATOR START" >> tmp/130_orchestrate.log

# 1) ModernBERT extraction process must finish
while pgrep -f "tmp/125_modernbert_extract.py" >/dev/null 2>&1; do sleep 20; done
echo "[$(date -u)] ModernBERT extraction done" >> tmp/130_orchestrate.log
cat assets/outputs/modernbert_extract_meta.json >> tmp/130_orchestrate.log 2>/dev/null

# 2) Gate with ModernBERT (only if extraction produced full output)
if [ -f assets/outputs/modernbert_extract_meta.json ]; then
  $PY -u tmp/127_gate_with_modernbert.py >> tmp/130_orchestrate.log 2>&1
  echo "[$(date -u)] gate MB done" >> tmp/130_orchestrate.log
fi

# 3) Wait for desklib model download to finish
while pgrep -f "desklib/model.safetensors" >/dev/null 2>&1; do sleep 20; done
echo "[$(date -u)] desklib download done" >> tmp/130_orchestrate.log
ls -lh assets/inputs/deberta_oof/desklib/desklib/model.safetensors >> tmp/130_orchestrate.log 2>&1

# 4) Extract desklib (XPU, memguard, only one XPU process at a time)
$PY -u tmp/128_desklib_extract.py >> tmp/130_orchestrate.log 2>&1
echo "[$(date -u)] desklib extraction done" >> tmp/130_orchestrate.log

# 5) Combined gate with both encoders
if [ -f assets/outputs/desklib_extract_meta.json ]; then
  $PY -u tmp/129_gate_both_encoders.py >> tmp/130_orchestrate.log 2>&1
  echo "[$(date -u)] combined gate done" >> tmp/130_orchestrate.log
fi
echo "[$(date -u)] ORCHESTRATOR END" >> tmp/130_orchestrate.log
