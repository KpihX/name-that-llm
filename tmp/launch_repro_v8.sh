#!/usr/bin/env bash
# Reproduction APEX v8 (0,696 LB) sur machines X — lanceur prêt pour 18:15.
# Règle : la VM PRÉPARE uniquement, tout le calcul est sur les machines X.
# Ne commit rien, ne soumet rien sur Kaggle. Fenêtre DSI 18:10-07:45,
# arrêt propre impératif avant 07:30 (kill dur à 07:00).
# Usage : ./launch_repro_v8.sh [host1 host2 ...]
#   Sans argument : scan frais et choix des 2 machines 24 Go les plus libres.
set -euo pipefail

HOME_DIR="$HOME"
WS="$HOME_DIR/workspace/hackathon-llm"
REPO="$WS/repo-nimda"
STAGE="$WS/repro-v8-staging"          # staging local (préparation VM)
REMOTE_BASE="/tmp/ntl-repro-v8"       # scratch X (jamais le home NFS 30 Go)
NB="nbs/Name_That_LLM.ipynb"         # APEX v8, 34 cellules, 21 code
KEY="$HOME_DIR/.ssh/muse-x"
KAGGLE_API="python3 $HOME_DIR/workspace/custom-connectors/custom.kaggle/bin/kaggle_api.py"
GATEWAY="allemagne.polytechnique.fr"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ---------- 0. Fenêtre DSI ----------
log "Vérification fenêtre DSI..."
python3 "$REPO/scripts/check_window.py" || { log "FENÊTRE FERMÉE — abandon"; exit 1; }

# ---------- Phase A (VM, préparation uniquement) ----------
log "Phase A : staging local dans $STAGE"
mkdir -p "$STAGE/kaggle-input/competitions/name-that-llm"
cp "$WS/resources/name-that-llm/train.csv" "$WS/resources/name-that-llm/test.csv" \
   "$WS/resources/name-that-llm/sample_submission.parquet" \
   "$STAGE/kaggle-input/competitions/name-that-llm/"
# Datasets de kernel-metadata.json (29) : téléchargement zip via API Kaggle (lecture seule).
# Chaque dataset est dézippé sous kaggle-input/<slug> (montage Kaggle = dernier segment du slug).
python3 - "$STAGE" "$KAGGLE_API" "$REPO" <<'PYEOF'
import json, subprocess, sys, zipfile, shutil
from pathlib import Path
stage = Path(sys.argv[1]); api = sys.argv[2].split(); repo = Path(sys.argv[3])
meta = json.loads((repo / "nbs/kernel-metadata.json").read_text())
inp = stage / "kaggle-input"
for slug in meta.get("dataset_sources", []):
    dest = inp / slug.split("/")[-1]
    if dest.exists() and any(dest.iterdir()):
        print(f"OK déjà présent: {slug}"); continue
    dest.mkdir(parents=True, exist_ok=True)
    z = stage / (slug.replace("/", "_") + ".zip")
    if not z.exists():
        print(f"DL {slug} ...")
        subprocess.run(api + ["download", f"datasets/download/{slug}", str(z)], check=True)
    with zipfile.ZipFile(z) as zh: zh.extractall(dest)
    print(f"OK {slug} -> {dest}")
print("Phase A datasets terminée.")
PYEOF

# ---------- Choix des machines ----------
if [ "$#" -gt 0 ]; then HOSTS=("$@"); else
  log "Scan frais des machines..."
  bash "$HOME_DIR/workspace/servers-polytechnique/scan.sh" > "$STAGE/scan-1815.txt" 2>&1 || true
  # TODO 18:15 : prendre les 2 premières machines 24 Go libres du scan (salles 31/34).
  # Secours manuel si le scan échoue : atlas ablette traquet (déjà autorisées).
  HOSTS=(atlas ablette)
fi

# ---------- Phase B (X) : déploiement + run ----------
for H in "${HOSTS[@]}"; do
  FQDN="$H.polytechnique.fr"
  log "=== $FQDN ==="
  ssh -o BatchMode=yes -i "$KEY" "ivann.kamdem-pouokam@$GATEWAY" true 2>/dev/null || true
  ssh -o BatchMode=yes -i "$KEY" "ivann.kamdem-pouokam@$FQDN" "mkdir -p $REMOTE_BASE && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && df -h /tmp | tail -1"
  rsync -az --delete -e "ssh -i $KEY" "$REPO/" "ivann.kamdem-pouokam@$FQDN:$REMOTE_BASE/repo/"
  rsync -az -e "ssh -i $KEY" "$STAGE/kaggle-input/" "ivann.kamdem-pouokam@$FQDN:$REMOTE_BASE/kaggle-input/"
  ssh -o BatchMode=yes -i "$KEY" "ivann.kamdem-pouokam@$FQDN" "bash -s" <<'REMOTE_EOF'
set -euo pipefail
cd /tmp/ntl-repro-v8
# venv torch GPU (recette validée nuit 09/12 : uv + cu121, python 3.12)
if [ ! -d venv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  uv venv --python 3.12 venv
  uv pip install --python venv/bin/python torch --index-url https://download.pytorch.org/whl/cu121
  uv pip install --python venv/bin/python nbconvert jupyter scikit-learn pandas numpy scipy transformers accelerate peft bitsandbytes safetensors
fi
export PATH="/tmp/ntl-repro-v8/venv/bin:$PATH"
# Arborescence Kaggle simulée : le notebook lit /kaggle/input/** par glob.
# Sur X il n'y a pas de /kaggle : on réécrit le préfixe dans la copie convertie.
mkdir -p /tmp/ntl-repro-v8/kaggle/input
cp -r /tmp/ntl-repro-v8/kaggle-input/* /tmp/ntl-repro-v8/kaggle/input/ 2>/dev/null || true
jupyter nbconvert --to script repo/nbs/Name_That_LLM.ipynb --output-dir /tmp/ntl-repro-v8 --output run_v8
sed -i 's#/kaggle/input#/tmp/ntl-repro-v8/kaggle/input#g' /tmp/ntl-repro-v8/run_v8.py
grep -c "ntl-repro-v8/kaggle/input" /tmp/ntl-repro-v8/run_v8.py
# Lancement gardé : kill dur à 07:00 (fenêtre ferme 07:45, propre à 07:30).
nohup bash -c 'timeout 39600 /tmp/ntl-repro-v8/venv/bin/python /tmp/ntl-repro-v8/run_v8.py' \
  > /tmp/ntl-repro-v8/run_v8.log 2>&1 &
echo "PID $! lancé sur $(hostname)"
REMOTE_EOF
done

log "Déployé sur : ${HOSTS[*]}"
log "Suivi : ssh <host> 'tail -f /tmp/ntl-repro-v8/run_v8.log'"
log "Critère repro : BA groupée par prompt (OOF train) ≈ 0,751648 (CV ledger v8) ± 0,01."
log "Le LB 0,696 ne se re-vérifie QUE par push+submit Kaggle ensuite (hors ce script)."
