#!/usr/bin/env python3
"""exp517 LOCAL orchestration only: stage multi-task family job on baudroie.

No heavy compute on the workstation.  Only the light label-free k=100 inferred
prompt grouping (tmp/257) is computed here.  Remote scratch is
/tmp/ntl/multitask/ (local NVMe, no NFS home writes).  The verified exp490/496
venv on baudroie (/tmp/ntl/insttrip/venv, torch 2.5.1+cu121, transformers
4.51.3) is reused read-only; the Qwen3-Embedding-0.6B model is staged from the
local cache.  The interpreter must resolve to cpython-3.12.15.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/517_multitask_stage.py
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
BASE = Path("/tmp/ntl/multitask")
IN = BASE / "in"
OUT = BASE / "out"
MODEL = BASE / "model"
STAGE = Path("/tmp/opencode/stage517")
# Existing, verified remote venv (exp490/496 stack): reused read-only.
VENV_PY = Path("/tmp/ntl/insttrip/venv/bin/python")
LOCAL_MODEL = ROOT / "assets" / "models" / "qwen3-embedding-0.6b"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json")


def sh(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    print("SH", cmd[:180], flush=True)
    return subprocess.run(cmd, shell=True, check=True, capture_output=capture, text=capture)


def xrun(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    return sh(f"xssh -m {HOST} run '{cmd}'", capture=capture)


def load_mod(alias: str, filename: str):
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
    r257 = load_mod("r257_517", "257_pb115_inferred_groups.py")
    groups = r257.infer_groups([str(t) for t in train["text"]], k=100)
    row_gid = np.full(len(train), -1, dtype=np.int32)
    for gi, idx in enumerate(groups):
        row_gid[idx] = gi
    if (row_gid < 0).any():
        raise RuntimeError("incomplete label-free inferred groups")
    np.save(STAGE / "row_gid.npy", row_gid)
    (STAGE / "canonical_classes.json").write_text(json.dumps(cg.CLASSES, indent=2) + "\n")
    stats = {
        "n_rows": int(len(train)), "n_groups": int(len(groups)),
        "group_sizes": [int(len(g)) for g in groups],
        "fold_counts": np.bincount(folds).tolist(),
        "outer0_fold_counts": np.bincount(folds[cg.context()["o0"]]).tolist(),
        "classes": cg.CLASSES, "host": HOST, "lambdas": [0.3, 1.0],
        "families": ["claude", "gemini", "glm", "gpt", "kimi", "qwen"],
    }
    (STAGE / "stage_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    for fn in MODEL_FILES:
        if not (LOCAL_MODEL / fn).is_file():
            raise RuntimeError(f"missing local model file {fn}")

    # 1. Fresh remote scratch.  Never touch shared /tmp/ntl/insttrip or ntl06b.
    xrun(f"rm -rf {BASE} && mkdir -p {IN} {OUT} {MODEL}")
    # 2. venv preflight: must resolve to the exact verified interpreter.
    pre = xrun(
        f"test -x {VENV_PY} && echo RESOLVED=$(readlink -f {VENV_PY}) && "
        f"{VENV_PY} -c \"import torch,transformers,numpy,pandas;print(torch.__version__,transformers.__version__)\" "
        "&& echo PREFLIGHT_OK && "
        "nvidia-smi --query-gpu=memory.total,memory.free,utilization.gpu --format=csv,noheader && "
        "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader",
        capture=True,
    )
    print(pre.stdout, flush=True)
    if "PREFLIGHT_OK" not in pre.stdout or "RESOLVED=" not in pre.stdout:
        raise RuntimeError(f"remote venv preflight failed\n{pre.stderr}\n{pre.stdout}")
    line = pre.stdout.split("RESOLVED=")[1].splitlines()[0]
    if "/cpython-3.12.15" not in line:
        raise RuntimeError(f"remote venv python is not cpython-3.12.15: {line}")
    if "2.5.1+cu121" not in pre.stdout or "4.51.3" not in pre.stdout:
        raise RuntimeError("remote venv is not the verified torch 2.5.1 / transformers 4.51.3 stack")

    # 3. Stage small inputs + job script, then the model (no other downloads).
    for local in (
        STAGE / "row_gid.npy", STAGE / "canonical_classes.json",
        ROOT / "assets/inputs/name-that-llm/train.csv",
        ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy",
        ROOT / "tmp/517_multitask_family.py",
    ):
        dest = IN / local.name if local.suffix in (".npy", ".json", ".csv") else BASE / local.name
        sh(f"xssh -m {HOST} scp {local} :{dest}")
    for fn in MODEL_FILES:
        sh(f"xssh -m {HOST} scp {LOCAL_MODEL / fn} :{MODEL / fn}")
    chk = xrun(
        f"ls -lh {IN} {MODEL} {BASE}/517_multitask_family.py | head -30; "
        "nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader",
        capture=True,
    )
    print(chk.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
