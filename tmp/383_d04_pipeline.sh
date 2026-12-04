#!/bin/bash
# D04 pipeline on murene: wait for the hf_transfer base download, validate all
# 8 shards via safetensors, run the geometry probe, then full 5-fold OOF
# extraction. Runs entirely on the remote host under /tmp/ntl/d04run/.
set -uo pipefail
cd /tmp/ntl/d04run || exit 1
PY=/tmp/ntl/venv/bin/python
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

# 1. Wait for 386_d04_curl_shards.sh to finish (up to 240 min).
for i in $(seq 1 1440); do
  if grep -q "ALL SHARDS READY" curl_shards.log 2>/dev/null; then break; fi
  if grep -q "FAIL " curl_shards.log 2>/dev/null; then
    log "SHARD DOWNLOAD FAILED"; tail -10 curl_shards.log; exit 1
  fi
  sleep 10
done
if ! grep -q "ALL SHARDS READY" curl_shards.log 2>/dev/null; then
  log "SHARD DOWNLOAD TIMEOUT"; exit 1
fi
log "base download done (all 8 shards)"

# 2. Build base24 and verify its 5 shards load through safetensors.
"$PY" 387_d04_make_base24.py || { log "BASE24 BUILD FAILED"; exit 1; }
if ! "$PY" - <<'PYEOF'
from safetensors import safe_open
from pathlib import Path
for i in range(1, 6):
    p = Path(f"base24/model-{i:05d}-of-00008.safetensors")
    with safe_open(str(p), framework="pt") as f:
        ks = list(f.keys())
        f.get_tensor(ks[0])
    print(f"shard{i}: {len(ks)} tensors OK")
PYEOF
then
  log "SHARD LOAD VERIFY FAILED"; exit 1
fi
log "base24 5 shards load OK"

# 3. Geometry probe: 8 rows/fold, KEEP=24, POOL=[1,3,5,7,11,15,19,23].
D04_PROBE=1 "$PY" 380_d04_extract_gpu.py > probe.log 2>&1 || { log "PROBE FAILED"; tail -20 probe.log; exit 1; }
log "probe done"
grep -E "loaded|DONE|coverage|acc=" probe.log | tail -12

# 4. Full extraction (resumes from cache; atomic per-batch files).
"$PY" 380_d04_extract_gpu.py > extract.log 2>&1
log "extraction finished"
grep -E "DONE|ALL SAVED|coverage" extract.log | tail -10
ls -l out/cedricyux_v33_oof.npy 2>/dev/null || log "OOF MISSING"
