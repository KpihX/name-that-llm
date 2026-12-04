#!/bin/bash
# Fetch the D04 OOF from murene and run the full canonical gate + stability
# + combo checks. Research-only: a winner is recorded as LOCAL_BEST, never
# promoted to BASELINE (no Kaggle ref / scored LB without a real submission).
set -uo pipefail
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
PY=.venv/bin/python
O=assets/outputs
HOST=murene.polytechnique.fr
REMOTE=/tmp/ntl/d04run/out/cedricyux_v33_oof.npy
LOCAL=$O/cedricyux_v33_oof.npy
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

# 1. Check remote OOF exists and is complete (2699 x 18 float64 = 388,656 B).
SZ=$(ssh -o BatchMode=yes "$HOST" "stat -c %s $REMOTE 2>/dev/null || echo 0")
# 2699*18*8 = 388656 data bytes + 128-byte numpy header = 388784 on disk.
if [[ "$SZ" -ne 388784 ]]; then
  log "REMOTE OOF NOT READY size=$SZ (want 388784)"; exit 1
fi
log "remote OOF ready ($SZ bytes)"

# 2. Fetch atomically.
scp -o BatchMode=yes "$HOST:$REMOTE" "$LOCAL.tmp" && mv -f "$LOCAL.tmp" "$LOCAL"
"$PY" -c "import numpy as np; a=np.load('$LOCAL'); assert a.shape==(2699,18) and np.isfinite(a).all(); print('OOF OK', a.shape)" || exit 1

# 3. Canonical gate F1/F2/F3.
OMP_NUM_THREADS=1 "$PY" scripts/canonical_gate.py --signal "$LOCAL" --name cedricyux_v33 \
  --out "$O/canonical_gate_cedricyux_v33.json" | tee "$O/canonical_gate_cedricyux_v33.out"

# 4. Strict fresh-seed + prompt-disjoint stability (tmp/379).
OMP_NUM_THREADS=1 "$PY" tmp/379_signal_stability.py --signal "$LOCAL" --name cedricyux_v33 \
  --out "$O/cedricyux_v33_stability.json" 2>&1 | tail -20

# 5. FAM/GLM combo cross-fit (tmp/381).
OMP_NUM_THREADS=1 "$PY" tmp/381_d04_combo.py --out "$O/cedricyux_v33_combo_meta.json" 2>&1 | tail -20

log "D04 GATE DONE — see $O/canonical_gate_cedricyux_v33.json"
