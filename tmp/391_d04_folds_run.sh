#!/bin/bash
# Run D04 extraction one fold per process (avoids cumulative GPU OOM), then
# assemble the 5 fold matrices into the canonical (2699,18) OOF. On murene only.
set -uo pipefail
cd /tmp/ntl/d04run || exit 1
PY=/tmp/ntl/venv/bin/python
GEOM="1_3_5_7_11_15_19_23_k24"
export HF_HUB_OFFLINE=1 DISABLE_KERNEL_MAPPING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

# Clean stale fold caches/outputs for this geometry only.
rm -f out/d04_logits_f*_${GEOM}.npy

for f in 0 1 2 3 4; do
  log "FOLD $f start"
  D04_FOLD=$f "$PY" 380_d04_extract_gpu.py > "extract_fold${f}.log" 2>&1
  rc=$?
  if [[ $rc -ne 0 ]] || [[ ! -f "out/d04_logits_f${f}_${GEOM}.npy" ]]; then
    log "FOLD $f FAILED rc=$rc"; tail -12 "extract_fold${f}.log"; exit 1
  fi
  grep -E "DONE" "extract_fold${f}.log" | tail -1
done

log "ASSEMBLING OOF"
"$PY" - <<'PYEOF'
import numpy as np
from pathlib import Path
out = Path("out")
g = "1_3_5_7_11_15_19_23_k24"
train = __import__("pandas").read_csv("assets/inputs/name-that-llm/train.csv")
folds = np.load("assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
N, K = len(train), 18
LOG = np.full((N, K), np.nan)
for f in range(5):
    rows = np.where(folds == f)[0]
    m = np.load(out / f"d04_logits_f{f}_{g}.npy")
    assert m.shape == (len(rows), K), (f, m.shape, len(rows))
    LOG[rows] = m
assert np.isfinite(LOG).all()
tmp = out / "cedricyux_v33_oof.npy.tmp"
with open(tmp, "wb") as fh:
    np.save(fh, LOG)
tmp.replace(out / "cedricyux_v33_oof.npy")
print("OOF ASSEMBLED", LOG.shape)
PYEOF
log "D04 EXTRACTION DONE"
