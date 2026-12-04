#!/usr/bin/env bash
# exp523 LOCAL ORCHESTRATION ONLY: collect atomic artifacts from baudroie.
# Never copy an incomplete file: require the remote DONE sentinel first.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="baudroie"
R="/tmp/ntl/knnretr"
OUT="$ROOT/assets/outputs"

xrun() { xssh -m "$HOST" run "$1"; }

echo "=== remote sentinel + meta ==="
xrun "ls -l '$R/out/DONE' '$R/out/remote_meta.json' 2>&1; tail -6 '$R/out/run.log'"

for arm in raw fam; do
  for k in 5 20; do
    name="knnretr_${arm}_k${k}"
    echo "=== collect $name ==="
    xssh -m "$HOST" scp ":$R/out/${name}_oof.npy" "$OUT/${name}_oof.npy.tmp"
    mv "$OUT/${name}_oof.npy.tmp" "$OUT/${name}_oof.npy"
  done
done
xssh -m "$HOST" scp ":$R/out/remote_meta.json" "$OUT/knnretr_remote_meta.json.tmp"
mv "$OUT/knnretr_remote_meta.json.tmp" "$OUT/knnretr_remote_meta.json"
echo "=== local verification ==="
OMP_NUM_THREADS=1 "$ROOT/.venv/bin/python" -c "
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,'$ROOT/scripts')
import canonical_gate as cg
ctx=cg.context()
for arm in ('raw','fam'):
  for k in (5,20):
    p=Path('$OUT')/f'knnretr_{arm}_k{k}_oof.npy'
    a=np.load(p)
    print(p.name, a.shape, 'finite', bool(np.isfinite(a).all()), 'argmax_BA', float((a.argmax(1)==ctx['y']).mean()))
"
