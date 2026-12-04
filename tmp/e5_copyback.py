#!/usr/bin/env python3
"""Atomic copy-back + validation of one e5-large-v2 fold OOF logit file.

Remote runs live in /tmp/ntl/ on an xssh campus GPU host; this orchestration
script only pulls the finished (n_fold, 18) logits and commits them locally.

Usage::

    .venv/bin/python tmp/e5_copyback.py --fold 1 --host ombrette
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
EXPECTED_ROWS = {0: 540, 1: 540, 2: 540, 3: 539, 4: 540}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--host", required=True)
    args = ap.parse_args()
    fold, host = args.fold, args.host

    remote = f"/tmp/ntl/ntl06b/out_e5/qwen3emb06b_oof_f{fold}.npy"
    proc = subprocess.run(
        ["xssh", "-m", host, "run", f"base64 -w0 {remote}"],
        capture_output=True,
        check=True,
    )
    raw = base64.b64decode(b"".join(proc.stdout.split()), validate=True)

    out = ROOT / "assets" / "outputs" / f"e5_oof_f{fold}.npy"
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(raw)
    logits = np.load(tmp)
    expected = EXPECTED_ROWS[fold]
    assert logits.shape == (expected, 18), f"fold{fold} shape {logits.shape} != {(expected, 18)}"
    assert logits.dtype == np.float32, f"fold{fold} dtype {logits.dtype}"
    assert np.isfinite(logits).all(), f"fold{fold} has non-finite logits"
    uniq = int(len(np.unique(logits.argmax(1))))
    assert uniq > 1, f"fold{fold} constant argmax ({uniq} class)"

    folds = np.load(ROOT / "assets" / "outputs" / "bge_folds.npy")
    train = pd.read_csv(ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    idx = np.where(folds == fold)[0]
    assert len(idx) == expected, f"local folds index count {len(idx)} != {expected}"
    acc = float((logits.argmax(1) == y[idx]).mean())

    meta = {
        "fold": fold,
        "host": host,
        "path": str(out),
        "shape": list(logits.shape),
        "finite": True,
        "uniq_argmax": uniq,
        "argmax_accuracy": round(acc, 6),
        "dead": bool(acc <= 0.10 or uniq <= 1),
    }
    if meta["dead"]:
        tmp.unlink(missing_ok=True)
        print(json.dumps(meta, indent=2))
        raise SystemExit("DEAD fold: refused to commit")
    tmp.replace(out)
    print(json.dumps(meta, indent=2))
    print(f"COMMITTED {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
