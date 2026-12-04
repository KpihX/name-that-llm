#!/usr/bin/env bash
# exp523 LOCAL ORCHESTRATION ONLY: stage inputs to baudroie, probe, launch full.
# Heavy compute runs exclusively on the remote GPU under /tmp/ntl/knnretr/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="baudroie"
R="/tmp/ntl/knnretr"
IN="$R/in"
OUT="$R/out"
PY="/tmp/ntl/insttrip/venv/bin/python"
MODEL="/tmp/ntl/insttrip/model"

xrun() { xssh -m "$HOST" run "$1"; }

echo "=== 1. fresh scratch (no stale dir exists) ==="
xrun "ls -ld '$R' 2>/dev/null || echo FRESH"
xrun "mkdir -p '$IN' '$OUT' '$R/probe'"

echo "=== 2. stage code + data (no model download) ==="
xssh -m "$HOST" scp "$ROOT/tmp/523_knnretr_remote.py" ":$R/523_knnretr_remote.py"
xssh -m "$HOST" scp "$ROOT/tmp/523_knnretr_predeclare.json" ":$IN/523_knnretr_predeclare.json"
xssh -m "$HOST" scp /tmp/opencode/newdata/412/novel_pool.parquet ":$IN/novel_pool.parquet"
xssh -m "$HOST" scp "$ROOT/assets/inputs/name-that-llm/train.csv" ":$IN/train.csv"
xssh -m "$HOST" scp "$ROOT/assets/inputs/utkarsh/ntl_lora_v3/folds.npy" ":$IN/folds.npy"
xrun "ls -lh '$IN' '$R/523_knnretr_remote.py' | tail -8"

echo "=== 3. venv + model preflight ==="
xrun "readlink -f $PY; test -x $PY && test -f $MODEL/model.safetensors && echo PREFLIGHT_OK; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader"

echo "=== 4. probe (2048 novel / 256 official) ==="
xrun "cd '$R' && HF_HOME=/tmp/ntl/hf TRITON_CACHE_DIR=/tmp/ntl/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor XDG_CACHE_HOME=/tmp/ntl/cache OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false $PY '$R/523_knnretr_remote.py' --in '$IN' --out '$R/probe' --model '$MODEL' --batch 16 --max-len 256 --temperature 0.05 --probe > '$R/probe/probe.log' 2>&1; tail -12 '$R/probe/probe.log'"

echo "=== 5. launch full run (remote background, native shell only) ==="
xrun "cd '$R' && nohup env HF_HOME=/tmp/ntl/hf TRITON_CACHE_DIR=/tmp/ntl/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor XDG_CACHE_HOME=/tmp/ntl/cache OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false $PY '$R/523_knnretr_remote.py' --in '$IN' --out '$OUT' --model '$MODEL' --batch 16 --max-len 256 --temperature 0.05 > '$OUT/run.log' 2>&1 & echo LAUNCHED_523"
xrun "tail -8 '$OUT/run.log'; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader"
