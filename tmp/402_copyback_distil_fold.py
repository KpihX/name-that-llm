#!/usr/bin/env python3
"""Atomically copy back + verify one DistilBERT fold-held OOF artifact from xssh.

Usage::

    .venv/bin/python tmp/402_copyback_distil_fold.py --host barbue --fold 0

The remote .npy is streamed to a temporary file, validated (shape, finiteness,
class diversity, held-out argmax accuracy against the recipe's CLASSES order),
then promoted with ``os.replace``. A failed validation leaves no partial
artifact in assets/outputs/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
REMOTE = "/tmp/ntl/ntl06b/out_distil/qwen3emb06b_oof_f{fold}.npy"

CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]


def main() -> int:
    """Fetch, validate and atomically promote one fold artifact.

    Returns:
        0 on success, 1 on validation failure.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True)
    ap.add_argument("--fold", type=int, required=True)
    args = ap.parse_args()

    dest = OUT / f"distil_oof_f{args.fold}.npy"
    tmp = dest.with_name(dest.name + ".tmp")
    cmd = ["xssh", "-m", args.host, "run", f"cat {REMOTE.format(fold=args.fold)}"]
    with tmp.open("wb") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE).returncode
    if rc != 0:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"xssh fetch failed rc={rc} for {args.host} fold{args.fold}")

    a = np.load(tmp)
    folds = np.load(OUT / "bge_folds.npy")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]])
    te = np.where(folds == args.fold)[0]
    acc = float((a.argmax(1) == y[te]).mean())
    expected_rows = 539 if args.fold == 3 else 540
    report = {
        "host": args.host,
        "fold": args.fold,
        "shape": list(a.shape),
        "finite": bool(np.isfinite(a).all()),
        "uniq_argmax": int(len(np.unique(a.argmax(1)))),
        "rows": int(len(te)),
        "accuracy": round(acc, 6),
    }
    print(json.dumps(report, indent=2))
    ok = (
        a.shape == (expected_rows, 18)
        and len(te) == expected_rows
        and np.isfinite(a).all()
        and len(np.unique(a.argmax(1))) > 1
        and acc > 0.10
    )
    if not ok:
        tmp.unlink(missing_ok=True)
        print("REJECTED: no artifact promoted")
        return 1
    os.replace(tmp, dest)
    print(f"COMMITTED {dest} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
