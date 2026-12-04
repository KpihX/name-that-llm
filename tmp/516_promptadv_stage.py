#!/usr/bin/env python3
"""exp516 LOCAL orchestration only: stage prompt-adversarial GRL job on saumon.

No heavy compute on the workstation.  Only the light label-free k=100 inferred
prompt grouping (tmp/257) is computed here.  Remote scratch is /tmp/ntl/promptadv/
(local NVMe, no NFS home writes).  The verified exp490 venv/model are reused
read-only; the interpreter must resolve to cpython-3.12.15.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/516_promptadv_stage.py
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

HOST = "saumon"
BASE = Path("/tmp/ntl/promptadv")
IN = BASE / "in"
OUT = BASE / "out"
STAGE = Path("/tmp/opencode/stage516")
# Verified exp490 infrastructure (torch 2.5.1+cu121, transformers 4.51.3).
VENV_PY = Path("/tmp/ntl/ntl06b/venv/bin/python")
MODEL_DIR = Path("/tmp/ntl/ntl06b/model")


def sh(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a local shell command (orchestration only)."""
    print("SH", cmd[:180], flush=True)
    return subprocess.run(cmd, shell=True, check=True, capture_output=capture, text=capture)


def xrun(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a command on the chosen xssh host."""
    return sh(f"xssh -m {HOST} run '{cmd}'", capture=capture)


def load_mod(alias: str, filename: str):
    """Import a numbered tmp/ module under a stable alias."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    STAGE.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    r257 = load_mod("r257_516", "257_pb115_inferred_groups.py")
    groups = r257.infer_groups([str(t) for t in train["text"]], k=100)
    row_gid = np.full(len(train), -1, dtype=np.int32)
    for gi, idx in enumerate(groups):
        row_gid[idx] = gi
    if (row_gid < 0).any():
        raise RuntimeError("incomplete label-free inferred groups")
    np.save(STAGE / "row_gid.npy", row_gid)
    (STAGE / "canonical_classes.json").write_text(json.dumps(cg.CLASSES, indent=2) + "\n")
    stats = {
        "n_rows": int(len(train)),
        "n_groups": int(len(groups)),
        "group_sizes": [int(len(g)) for g in groups],
        "fold_counts": np.bincount(folds).tolist(),
        "outer0_fold_counts": np.bincount(folds[cg.context()["o0"]]).tolist(),
        "classes": cg.CLASSES,
        "host": HOST,
        "lambdas": [0.1, 0.5],
    }
    (STAGE / "stage_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    # 1. Fresh remote scratch; never touch shared /tmp/ntl/ntl06b or famtrip.
    xrun(f"rm -rf {BASE} && mkdir -p {IN} {OUT}")
    # 2. venv/model preflight + live GPU state.
    pre = xrun(
        f"test -x {VENV_PY} && test -f {MODEL_DIR}/model.safetensors && "
        f"echo RESOLVED=$(readlink -f {VENV_PY}) && "
        f"{VENV_PY} -c \"import torch,transformers,numpy;print(torch.__version__,transformers.__version__)\" "
        "&& echo PREFLIGHT_OK && "
        "nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader && "
        "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader",
        capture=True,
    )
    print(pre.stdout, flush=True)
    if "PREFLIGHT_OK" not in pre.stdout or "RESOLVED=" not in pre.stdout:
        raise RuntimeError(f"remote venv/model preflight failed\n{pre.stderr}\n{pre.stdout}")
    if "/cpython-3.12.15" not in pre.stdout.split("RESOLVED=")[1].splitlines()[0]:
        raise RuntimeError("remote venv python is not cpython-3.12.15")

    # 3. Stage small inputs + job script (no downloads, no model copy).
    for local in (
        STAGE / "row_gid.npy",
        STAGE / "canonical_classes.json",
        ROOT / "assets/inputs/name-that-llm/train.csv",
        ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy",
        ROOT / "tmp/516_promptadv_grl.py",
    ):
        sh(f"xssh -m {HOST} scp {local} :{IN / local.name}")
    chk = xrun(
        f"ls -lh {IN} {BASE}/516_promptadv_grl.py; "
        "nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader",
        capture=True,
    )
    print(chk.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
