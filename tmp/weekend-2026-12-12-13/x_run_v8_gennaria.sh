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
# Correctif 2026-12-11 : le fetcher v2 écrit ses progrès dans
# fetch-progress-repro-v8-manifest.json (passe principale) et
# fetch-progress-repro-v8-manifest-perfile.json (passe par fichier),
# PAS dans fetch-progress.json (v1, obsolète, 30 échecs la nuit dernière).
# On exige __total__ done ET 0 échec dans le détail, sinon abandon.
# gennaria: passe principale 27 ok/97 échecs (URLs expirées) + retry 67/0 le 13/12 08:24 = copie complète vérifiée (589 Go)
for pf in "$BASE/fetch-progress-repro-v8-manifest-retry-gennaria.json" "$BASE/fetch-progress-repro-v8-manifest-perfile.json"; do
  if [ ! -f "$pf" ]; then log "MANQUANT: $pf — phase A incomplète, abandon"; exit 1; fi
  if ! python3 - "$pf" <<'PY'
import json, re, sys
d = json.load(open(sys.argv[1]))
t = d.get("__total__", {})
if t.get("status") != "done":
    sys.exit(1)
m = re.search(r"(\d+) échecs", t.get("detail", ""))
if m and int(m.group(1)) != 0:
    sys.exit(2)
sys.exit(0)
PY
  then log "Phase A non terminée ou avec échecs selon $pf — abandon"; exit 1; fi
done
log "Phase A terminée (2 passes) — vérifiée."

# Données compétition (train/test/sample) attendues par le notebook sous
# /kaggle/input/competitions/name-that-llm/ (ou /kaggle/input/name-that-llm/).
if [ ! -f "$IN/competitions/name-that-llm/train.csv" ]; then
  log "MANQUANT: $IN/competitions/name-that-llm/train.csv — rsync la compétition d'abord, abandon"; exit 1
fi
# Correctif 2026-12-12 18:15 : le test.csv local (3 lignes) déclenche
# FAST_COMMIT dans le notebook, qui saute alors comp_stack/infer/V1 —
# aucune reproduction. Le staging repro remplace test.csv par le train
# (id,text, 2699 lignes) ; garde dure ici pour ne plus lancer un smoke
# en croyant lancer la repro.
TEST_ROWS=$(python3 -c "import csv,sys; print(sum(1 for _ in csv.reader(open(sys.argv[1])))-1)" "$IN/competitions/name-that-llm/test.csv" 2>/dev/null || echo 0)
if [ "${TEST_ROWS:-0}" -lt 50 ]; then
  log "TEST TROP PETIT ($TEST_ROWS lignes) — FAST_COMMIT sauterait l'inférence, abandon"; exit 1
fi
log "test.csv repro : $TEST_ROWS lignes (train-as-test, pas de FAST_COMMIT)"

# ---------- 2. venv torch GPU (recette validée nuit 09/12 : uv + cu121, python 3.12) ----------
# Correctif 2026-12-12 13:30 : le 1er lancement (08:18) est mort sur
# ModuleNotFoundError: numpy. Cause : la 2e installation, non épinglée, a tiré
# torch 2.15/cu13 et le cache uv par défaut (home NFS, quota 30 Go) a dépassé
# le quota -> installation avortée, mais le script lançait quand même le run.
# Correctifs : cache uv dans /tmp, torch épinglé 2.15.0 (cu13, driver lieu
# 620.85 ; transformers 5.27 exige torch >= 2.6, donc pas de retour cu121
# 2.5.1), lightgbm ajouté (importé par le notebook), réparation si venv
# incomplet, échec dur si l'installation échoue.
export UV_CACHE_DIR="$WORK/uv-cache"
mkdir -p "$UV_CACHE_DIR"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -d "$WORK/venv" ]; then
  uv venv --python 3.12 "$WORK/venv" || { log "uv venv ÉCHOUÉ — abandon"; exit 1; }
fi
if ! "$WORK/venv/bin/python" -c "import numpy, pandas, sklearn, lightgbm, transformers, peft, bitsandbytes, torch, pyarrow, IPython, pip" >/dev/null 2>&1; then
  log "venv incomplet — installation/réparation des dépendances (cache $UV_CACHE_DIR)"
  # pyarrow ajouté 2026-12-12 : le run de 14:41 est mort en quelques
  # secondes sur pd.read_parquet (ImportError pyarrow/fastparquet).
  # pip ajouté 2026-12-13 : le venv uv n'a pas pip, le stage GSQ du
  # notebook (python -m pip install --no-index des wheels offline)
  # était sauté (GSQ SKIPPED, tentative 2/3 du 12/12 21:35).
  uv pip install --python "$WORK/venv/bin/python" "torch==2.15.0" \
    nbconvert jupyter ipython scikit-learn pandas numpy scipy transformers accelerate peft bitsandbytes safetensors lightgbm pyarrow pip \
    || { log "installation dépendances ÉCHOUÉE — abandon, pas de lancement"; exit 1; }
  "$WORK/venv/bin/python" -c "import numpy, pandas, sklearn, lightgbm, peft, bitsandbytes, torch, pyarrow; from transformers import AutoModelForCausalLM; print('deps OK, torch', torch.__version__)" \
    || { log "vérification imports ÉCHOUÉE — abandon"; exit 1; }
  log "venv réparée/vérifiée"
else
  log "venv déjà complète"
fi
export PATH="$WORK/venv/bin:$PATH"

# ---------- 3. Conversion notebook + réécriture des 3 préfixes /kaggle ----------
mkdir -p "$WORK/working" "$WORK/temp"
jupyter nbconvert --to script "$NB" --output-dir "$WORK" --output run_v8 >>"$LOG" 2>&1 || { log "nbconvert ÉCHOUÉ"; exit 1; }
sed -i "s#/kaggle/input#$IN#g; s#/kaggle/working#$WORK/working#g; s#/kaggle/temp#$WORK/temp#g" "$WORK/run_v8.py"
# Adaptation mono-GPU 2026-12-12 : le stage GSQ du notebook (pensé pour
# Kaggle 2xT4) lance 2 workers, CUDA_VISIBLE_DEVICES=0 et =1. Sur une
# machine X à 1 GPU, le worker 1 ne voit aucun GPU et le stage échoue.
# On force 1 worker (même calcul, séquentiel sur le GPU unique).
sed -i "s/worker_count = min(2, len(texts))/worker_count = min(1, len(texts))/" "$WORK/run_v8.py"
grep -q "worker_count = min(1, len(texts))" "$WORK/run_v8.py" \
  && log "GSQ mono-GPU : worker_count=1 appliqué" \
  || log "ATTENTION: patch GSQ worker_count non trouvé dans run_v8.py"

# ---------- 3b. Correctifs tentative 2/3 (12/12 21:35 -> mort 22:53) ----------
# (a) V1 : ntl-segrun exige GLIBC_2.38 + GLIBCXX_3.4.32, AlmaLinux 9 des
# machines X est en glibc 2.34 / GLIBCXX 3.4.29 — smoke V1 mort après
# 4 720 s d'infer. Correctif vérifié 13/12 07:28 sur lieu (tokenize OK,
# exit 0) : userland Ubuntu noble (libc6 2.39 + libstdc++6/libgcc-s1 14.2)
# extrait dans $WORK/glibc-fix/root, binaire lancé via son ld-linux avec
# --library-path (wrapper shell à la place de la copie directe).
# (b) comp_stack : find_checkpoint prenait le 1er config.json qwen3/4096
# trié, un dossier base_config SANS poids (puis un base/ avec index mais
# sans shards, puis le modèle d'embedding) au lieu de qwen-3 8b-base —
# comp_stack mort à 985 s, COMP SKIPPED. Patch : exiger de vrais shards
# et exclure les chemins embedding pour les recherches par model_type.
GLIBC_ROOT="$WORK/glibc-fix/root"
GLIBC_LD="$GLIBC_ROOT/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
if [ ! -x "$GLIBC_LD" ]; then
  log "glibc-fix absent — téléchargement userland noble (libc6 2.39, libstdc++6/libgcc-s1 14.2)"
  mkdir -p "$WORK/glibc-fix/debs" "$GLIBC_ROOT"
  B="http://archive.ubuntu.com/ubuntu/pool/main/g"
  ( cd "$WORK/glibc-fix/debs" \
    && curl -sSLO --max-time 180 "$B/glibc/libc6_2.39-0ubuntu8.13_amd64.deb" \
    && curl -sSLO --max-time 180 "$B/gcc-14/libstdc++6_14.2.0-4ubuntu2~24.04.2_amd64.deb" \
    && curl -sSLO --max-time 180 "$B/gcc-14/libgcc-s1_14.2.0-4ubuntu2~24.04.2_amd64.deb" ) \
    || { log "téléchargement glibc-fix ÉCHOUÉ — abandon (V1 mourrait après l'infer)"; exit 1; }
  for d in "$WORK"/glibc-fix/debs/*.deb; do
    rm -rf "$WORK/glibc-fix/x"; mkdir -p "$WORK/glibc-fix/x"
    ( cd "$WORK/glibc-fix/x" && ar x "$d" && tar -xf data.tar.* -C "$GLIBC_ROOT" ) \
      || { log "extraction glibc-fix ÉCHOUÉE ($d) — abandon"; exit 1; }
  done
fi
"$GLIBC_LD" --version >/dev/null 2>&1 \
  || { log "loader glibc-fix inutilisable ($GLIBC_LD) — abandon"; exit 1; }
log "glibc-fix OK : $("$GLIBC_LD" --version | head -1)"
python3 - "$WORK/run_v8.py" "$WORK" <<'PY' || { log "patch run_v8.py (V1 wrapper / find_checkpoint) ÉCHOUÉ — abandon"; exit 1; }
import sys
path, work = sys.argv[1], sys.argv[2]
src = open(path).read()

old_v1 = '''shutil.copy(_ok[0], V1_BIN / "ntl-segrun")
os.chmod(V1_BIN / "ntl-segrun", 0o755)'''
new_v1 = '''shutil.copy(_ok[0], V1_BIN / "ntl-segrun.real")
os.chmod(V1_BIN / "ntl-segrun.real", 0o755)
(V1_BIN / "ntl-segrun").write_text(
    "#!/bin/sh\\n"
    "# glibc 2.39 userland : Alma 9 = glibc 2.34, ntl-segrun exige 2.38/GLIBCXX 3.4.32\\n"
    "exec %s/glibc-fix/root/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 "
    "--library-path \\"%s/glibc-fix/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}\\" "
    "%s/temp/v1-bin/ntl-segrun.real \\"$@\\"\\n"
)
os.chmod(V1_BIN / "ntl-segrun", 0o755)''' % (work, work, work)
assert src.count(old_v1) == 1, f"V1 copy block count={src.count(old_v1)}"
src = src.replace(old_v1, new_v1)

old_fc = """        if dir_name or (c.get('model_type') == model_type and (hidden is None or c.get('hidden_size') == hidden)):
            return os.path.dirname(cfg)"""
new_fc = """        if dir_name or (c.get('model_type') == model_type and (hidden is None or c.get('hidden_size') == hidden)):
            _d = os.path.dirname(cfg)
            if dir_name:
                return _d
            if 'embedding' in _d:
                continue
            _idx = os.path.join(_d, 'model.safetensors.index.json')
            _shards = []
            if os.path.exists(_idx):
                try:
                    _shards = sorted(set(json.load(open(_idx)).get('weight_map', {}).values()))
                except Exception:
                    _shards = []
            if (os.path.exists(os.path.join(_d, 'model.safetensors'))
                    or os.path.exists(os.path.join(_d, 'pytorch_model.bin'))
                    or (_shards and all(os.path.exists(os.path.join(_d, s)) for s in _shards))):
                return _d
            continue"""
# comp_stack.py est embarqué en chaîne échappée dans la cellule
# %%writefile de run_v8.py : on injecte le patch juste après cette
# cellule, il s'applique au fichier écrit, avant son exécution.
inject = (
    "\n# patch local find_checkpoint : shards reels, hors embedding (13/12)\n"
    "import pathlib as _pl\n"
    "_p = _pl.Path(%r)\n"
    "_s = _p.read_text()\n"
    "_old = %r\n"
    "_new = %r\n"
    "assert _s.count(_old) == 1, 'find_checkpoint block count=' + str(_s.count(_old))\n"
    "_p.write_text(_s.replace(_old, _new))\n"
    "print('comp_stack find_checkpoint patché (shards réels, hors embedding)')\n"
) % (work + "/comp_stack.py", old_fc, new_fc)
lines = src.splitlines(True)
hits = [i for i, l in enumerate(lines) if "run_cell_magic('writefile', 'comp_stack.py'" in l]
assert len(hits) == 1, f"writefile comp_stack count={len(hits)}"
lines.insert(hits[0] + 1, inject)
# GSQ mono-GPU (13/12) : worker_count forcé à 1 plus haut, mais le worker
# shardait en dur indices[worker_id::2] (pensé 2xT4) -> 1 worker ne
# couvrait que les lignes paires (1350/2699), combine assert seen.all()
# échouait, GSQ SKIPPED tentative 3/3. Stride 1 = toutes les lignes.
inject_gsq = (
    "\n# patch local GSQ stride mono-GPU (13/12)\n"
    "import pathlib as _pl2\n"
    "_p2 = _pl2.Path(%r)\n"
    "_s2 = _p2.read_text()\n"
    "_old2 = '[args.worker_id::2]'\n"
    "assert _s2.count(_old2) == 1, 'gsq stride count=' + str(_s2.count(_old2))\n"
    "_p2.write_text(_s2.replace(_old2, '[args.worker_id::1]'))\n"
    "print('gsq_infer stride patché (mono-GPU, toutes les lignes)')\n"
) % (work + "/gsq_infer.py",)
hits = [i for i, l in enumerate(lines) if "run_cell_magic('writefile', 'gsq_infer.py'" in l]
assert len(hits) == 1, f"writefile gsq_infer count={len(hits)}"
lines.insert(hits[0] + 1, inject_gsq)
src = "".join(lines)
open(path, "w").write(src)
print("patches V1 wrapper + find_checkpoint appliqués")
PY
log "patches tentative 3 : wrapper glibc V1 + find_checkpoint (shards réels, hors embedding)"
# Modèles extra (13/12) : comp_stack exige qwen2/3584 (Qwen2.5-7B) et
# qwen3/2560 (Qwen3-4B-base), absents du manifeste principal. Téléchargés
# dans $WORK/models-extra (/Data plein) via repro-v8-manifest-extra-models.tsv,
# symlinkés dans l'arbre input (glob **/config.json suit les symlinks, vérifié).
for rel in "qwen2.5/Transformers/7b/1" "qwen-3/Transformers/4b-base/1"; do
  if [ -f "$WORK/models-extra/$rel/config.json" ] && [ ! -e "$IN/$rel/config.json" ]; then
    mkdir -p "$(dirname "$IN/$rel")"
    ln -sfn "$WORK/models-extra/$rel" "$IN/$rel"
    log "modèle extra symlinké : $rel"
  fi
done
if grep -q "/kaggle/" "$WORK/run_v8.py"; then
  log "ATTENTION: références /kaggle restantes:"; grep -n "/kaggle/" "$WORK/run_v8.py" | head -5 | tee -a "$LOG"
else
  log "Aucune référence /kaggle restante dans run_v8.py"
fi
grep -c "$WORK/working" "$WORK/run_v8.py" | xargs -I{} log "références working réécrites: {}"

# ---------- 4. Lancement détaché ----------
# Garde GPU (2026-12-12) : ne jamais lancer sur un GPU pris par un autre
# étudiant (lieu occupé à 100 % / 23,6 Go le 12/12 après reboot ~12:08).
# Exit 3 = GPU occupé, le watcher réessaiera.
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -n "${GPU_USED:-}" ] && [ "$GPU_USED" -gt 1000 ] 2>/dev/null; then
  log "GPU OCCUPÉ (${GPU_USED} MiB utilisés) — pas de lancement (exit 3)"
  exit 3
fi
if pgrep -f "run_v8.py" >/dev/null 2>&1; then
  log "run_v8.py déjà en cours — pas de relance"; exit 0
fi
# Correctif 2026-12-12 20:00 : le notebook contient 14 cellules
# %%writefile. nbconvert --to script les convertit en
# get_ipython().run_cell_magic('writefile', ...) — valide sous le kernel
# IPython de Kaggle, mais NameError: get_ipython is not defined en python
# plain (tentative 1/3 morte ligne 269 le 12/12 18:34, après 8 s de setup).
# On exécute donc le script converti via ipython, comme sous Kaggle,
# sans changer la logique du modèle. IPYTHONDIR dans /tmp pour ne rien
# écrire dans le home NFS (quota 30 Go).
export IPYTHONDIR="$WORK/ipython"
mkdir -p "$IPYTHONDIR"
# Archivage du run précédent (log + submission) avant écrasement.
ARCH="$WORK/archive-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ARCH"
for f in "$WORK/run_v8.log" "$WORK/working/submission.parquet" "$WORK/working/v1/smoke.log"; do
  [ -f "$f" ] && cp "$f" "$ARCH/" 2>/dev/null
done
log "run précédent archivé dans $ARCH"
# USE_HUB_KERNELS=NO (2026-12-13) : qwen_groups mort sur le kernel
# 'rotary' hub (digest mismatch, transformers 5.27/torch215-cu132) —
# QWEN GROUPS SKIPPED tentative 2/3. Fallback torch natif localement.
export USE_HUB_KERNELS=NO
nohup bash -c "timeout 39600 $WORK/venv/bin/ipython $WORK/run_v8.py" \
  > "$WORK/run_v8.log" 2>&1 < /dev/null &
echo "RUN-PID $!" | tee -a "$LOG"
log "Run v8 lancé — suivi : tail -f $WORK/run_v8.log"
log "Critère repro : BA groupée par prompt (OOF train) ≈ 0,751648 (CV ledger v8) ± 0,01."
log "Le LB 0,696 ne se re-vérifie QUE par push+submit Kaggle ensuite (hors ce script)."
