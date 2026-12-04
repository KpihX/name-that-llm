#!/bin/bash
# D04 pipeline on murene: wait for the hf_transfer base download, validate all
# 8 shards via safetensors, run the geometry probe, then full 5-fold OOF
# extraction. Runs entirely on the remote host under /tmp/ntl/d04run/.
set -uo pipefail
cd /tmp/ntl/d04run || exit 1
PY=/tmp/ntl/venv/bin/python
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

# 1. Wait for 384_d04_hf_download.py to finish (up to 90 min).
for i in $(seq 1 540); do
  if grep -q "DOWNLOADED" hf_download.log 2>/dev/null; then break; fi
  if ! pgrep -f "384_d04_hf_download.py" >/dev/null 2>&1; then
    if ! grep -q "DOWNLOADED" hf_download.log 2>/dev/null; then
      log "HF DOWNLOAD ENDED WITHOUT SUCCESS"; tail -10 hf_download.log; exit 1
    fi
  fi
  sleep 10
done
if ! grep -q "DOWNLOADED" hf_download.log 2>/dev/null; then
  log "HF DOWNLOAD TIMEOUT"; exit 1
fi
log "base download done"

# 2. Verify all 8 shards load through safetensors (header + first tensor).
if ! "$PY" - <<'PYEOF'
from safetensors import safe_open
from pathlib import Path
for i in range(1, 9):
    p = Path(f"base/model-{i:05d}-of-00008.safetensors")
    with safe_open(str(p), framework="pt") as f:
        ks = list(f.keys())
        f.get_tensor(ks[0])
    print(f"shard{i}: {len(ks)} tensors OK")
PYEOF
then
  log "SHARD LOAD VERIFY FAILED"; exit 1
fi
log "all 8 shards load OK"

# 3. Geometry probe: 8 rows/fold, KEEP=24, POOL=[1,3,5,7,11,15,19,23].
D04_PROBE=1 "$PY" 380_d04_extract_gpu.py > probe.log 2>&1 || { log "PROBE FAILED"; tail -20 probe.log; exit 1; }
log "probe done"
grep -E "loaded|DONE|coverage|acc=" probe.log | tail -12

# 4. Full extraction (resumes from cache; atomic per-batch files).
"$PY" 380_d04_extract_gpu.py > extract.log 2>&1
log "extraction finished"
grep -E "DONE|ALL SAVED|coverage" extract.log | tail -10
ls -l out/cedricyux_v33_oof.npy 2>/dev/null || log "OOF MISSING"
