#!/bin/bash
# Piste F 2026-12-21: different-family backbone, HF selective download direct on X.
# Env: ARM HF_REPO POOL_CSV TARGET_MODULES FOLD (single fold per host)
set -u
ARM="${ARM:?}"; FOLD="${FOLD:?}"; HF_REPO="${HF_REPO:?}"
ROOT="${READER_ROOT:-/tmp/ntl/fam21}"; OUTDIR="${OUTDIR:-out}"; cd "$ROOT" || exit 1
exec 9>"$ROOT/.chain.lock"; flock -n 9 || { echo "chaine deja en cours"; exit 3; }
log(){ echo "[$(date '+%F %T')] $ARM f$FOLD $*"; }
# Hard window guard: weekday daytime 07:45-18:10 forbidden; no fold start after 06:00
DOW=$(date +%u); H=$(date +%H%M)
if [ "$DOW" -le 5 ] && [ "$H" -ge 0600 ] && [ "$H" -lt 1810 ]; then log "hors fenetre/cutoff dow=$DOW $H"; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU occupe ${USED}MiB abandon"; exit 3; fi
log "debut GPU ${USED}MiB $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) df_tmp=$(df -BG --output=avail /tmp|tail -1) repo=$HF_REPO pool=$POOL_CSV targets=$TARGET_MODULES"
mkdir -p base "$OUTDIR"
# Selective HF download: config/tokenizer/index + model shards only (files.txt staged)
while read -r f sz; do
  [ -n "$f" ] || continue
  if [ -f "base/$f" ] && [ "$(stat -c%s "base/$f")" = "$sz" ]; then log "reuse $f $sz"; continue; fi
  log "download $f $sz"
  curl -fL --retry 5 --retry-delay 15 -C - -o "base/$f.part" "https://huggingface.co/$HF_REPO/resolve/main/$f" || { log "curl ECHOUE $f"; exit 3; }
  GOT=$(stat -c%s "base/$f.part")
  if [ "$GOT" != "$sz" ]; then log "taille $f got=$GOT want=$sz"; exit 3; fi
  mv "base/$f.part" "base/$f"
done < files.txt
[ -f base/config.json ] || { log "base/config.json absent"; exit 3; }
export UV_CACHE_DIR="$ROOT/uv-cache" UV_HTTP_TIMEOUT=600; mkdir -p "$UV_CACHE_DIR"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d venv ] || uv venv --python 3.12 venv || exit 1
if ! venv/bin/python -c "import torch,transformers,peft,pandas,numpy,safetensors" >/dev/null 2>&1; then
  log "install deps"; ok=0
  for i in 1 2 3; do uv pip install --python venv/bin/python "torch==2.15.0" transformers accelerate peft safetensors pandas numpy && { ok=1; break; }; log "deps tentative $i echouee"; sleep 30; done
  [ $ok -eq 1 ] || { log "deps ECHOUE"; exit 3; }
fi
venv/bin/python -m py_compile train_fam.py || { log "py_compile ECHOUE"; exit 1; }
venv/bin/python - <<'PY' || exit 1
import torch, transformers, json
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "transformers", transformers.__version__, flush=True)
cfg = json.load(open("base/config.json"))
print("config", cfg.get("architectures"), cfg.get("hidden_size"), cfg.get("num_hidden_layers"), flush=True)
PY
# Re-check GPU/window immediately before train
DOW=$(date +%u); H=$(date +%H%M)
if [ "$DOW" -le 5 ] && [ "$H" -ge 0600 ] && [ "$H" -lt 1810 ]; then log "cutoff avant train dow=$DOW $H"; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-9999}" -gt 1000 ]; then log "GPU repris avant train ${USED}MiB"; exit 3; fi
log "train start"
timeout 5400 env ARM="$ARM" FOLD="$FOLD" READER_ROOT="$ROOT" OUTDIR="$OUTDIR" \
  HEAD=mlp BS=8 EPOCHS=4 SEED=42 POOL_CSV="$POOL_CSV" TARGET_MODULES="$TARGET_MODULES" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USE_HUB_KERNELS=NO \
  venv/bin/python train_fam.py > "$OUTDIR/${ARM}_f${FOLD}.log" 2>&1
RC=$?; log "train exit $RC"; tail -n 8 "$OUTDIR/${ARM}_f${FOLD}.log"
[ $RC -eq 0 ] || exit $RC
echo done > "$OUTDIR/${ARM}_f${FOLD}.done"
log "TERMINE"
