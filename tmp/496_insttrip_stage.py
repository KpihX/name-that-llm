#!/usr/bin/env python3
"""exp496 LOCAL orchestration only: stage inputs + model to baudroie, preflight.

No model training on this workstation.  All heavy work runs on one idle xssh
host under /tmp/ntl/insttrip/ (local NVMe scratch, no NFS home writes).  The
label-free k=100 inferred prompt groups are computed here (light CPU) with the
pre-declared tmp/257 implementation; the outer0 mask comes from the canonical
gate context so that outer0 labels are NEVER used during fit.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/496_insttrip_stage.py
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

HOST = "baudroie"
BASE = Path("/tmp/ntl/insttrip")
IN = BASE / "in"
OUT = BASE / "out"
STAGE = Path("/tmp/opencode/stage496")
MODEL_LOCAL = ROOT / "assets/models/qwen3-embedding-0.6b"


def sh(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a local shell command (orchestration only)."""
    print("SH", cmd[:200], flush=True)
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
    ctx = cg.context()
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    r257 = load_mod("r257_496", "257_pb115_inferred_groups.py")
    groups = r257.infer_groups([str(t) for t in train["text"]], k=100)
    row_gid = np.full(len(train), -1, dtype=np.int32)
    for gi, idx in enumerate(groups):
        row_gid[idx] = gi
    if (row_gid < 0).any():
        raise RuntimeError("incomplete label-free inferred groups")
    np.save(STAGE / "row_gid.npy", row_gid)
    np.save(STAGE / "outer0_mask.npy", ctx["m0"])
    (STAGE / "canonical_classes.json").write_text(json.dumps(cg.CLASSES, indent=2) + "\n")
    stats = {
        "n_rows": int(len(train)),
        "n_groups": int(len(groups)),
        "fold_counts": np.bincount(folds).tolist(),
        "outer0_n": int(ctx["m0"].sum()),
        "outer0_per_fold": [int(np.intersect1d(np.where(folds == f)[0], ctx["o0"]).size)
                            for f in range(5)],
        "classes": cg.CLASSES,
    }
    (STAGE / "stage_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)

    # 1. Fresh input dir only (venv/model are streamed in separately from the
    #    sibling host and must not be wiped here).
    xrun(f"mkdir -p {IN} {OUT}")
    # 2. Stage small inputs + the remote job script.
    for local in (
        STAGE / "row_gid.npy",
        STAGE / "outer0_mask.npy",
        STAGE / "canonical_classes.json",
        ROOT / "assets/inputs/name-that-llm/train.csv",
        ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy",
        ROOT / "tmp/496_insttrip_triplet.py",
    ):
        dest = IN / local.name if local.name.endswith((".npy", ".json", ".csv")) else BASE / local.name
        sh(f"xssh -m {HOST} scp {local} :{dest}")
    # 3. Model weights + venv are streamed from the sibling host (see launch
    #    command); verify they are present before the probe.
    chk = xrun(
        f"ls -lh {IN} {BASE}/model/model.safetensors {BASE}/496_insttrip_triplet.py; "
        f"{BASE}/venv/bin/python -c \"import torch,transformers;print('STACK',torch.__version__,transformers.__version__,torch.cuda.is_available())\"; "
        f"nvidia-smi --query-gpu=memory.free --format=csv,noheader", capture=True,
    )
    print(chk.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
