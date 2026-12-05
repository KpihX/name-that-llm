#!/usr/bin/env python3
"""Inspect HF `taylorseries/ntl-reader14b` features.npz on the xssh scratch host.

Prints keys/shapes/dtypes, checks id alignment to the official 2699 train rows,
and (when a (2699,d) feature matrix with aligned ids exists) builds a
prompt-disjoint fold-held ridge readout for canonical_gate.py. Atomic writes.

Examples::

    >>> # .venv/bin/python tmp/430_inspect_reader14b.py /tmp/ntl/reader14b/features.npz  # doctest: +SKIP
    keys: ['features', 'ids']
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Inspect the npz and emit a fold-held OOF matrix when id-aligned.

    Args:
        argv[1]: path to features.npz (default /tmp/ntl/reader14b/features.npz).

    Returns:
        None; prints an inspection report; writes OOF atomically if possible.

    Examples::

        >>> main()  # doctest: +SKIP
        keys: ['features', 'ids']
    """
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ntl/reader14b/features.npz")
    z = np.load(p, allow_pickle=True)
    print("keys:", z.files, flush=True)
    for k in z.files:
        a = z[k]
        print(f"  {k}: shape={a.shape} dtype={a.dtype} sample={str(a.ravel()[:3])[:120]}", flush=True)

    id_key = next((k for k in z.files if "id" in k.lower()), None)
    feat_key = next((k for k in z.files if "feat" in k.lower() or "hidden" in k.lower() or "emb" in k.lower()), None)
    print("id_key", id_key, "feat_key", feat_key, flush=True)
    if id_key is None or feat_key is None:
        return

    ids = z[id_key].astype(str)
    X = z[feat_key]
    print("n_ids", len(ids), "unique", len(set(ids.tolist())), "X", X.shape, flush=True)

    tr = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    id2row = {str(r.id): i for i, r in enumerate(tr.itertuples())}
    matched = sum(1 for x in ids if x in id2row)
    print("id overlap with official train", matched, "/", len(ids), flush=True)
    if matched != len(ids) or len(ids) != 2699:
        print("not a 2699-row id-aligned OOF source; no readout", flush=True)
        return

    # Scatter into train order and build a prompt-disjoint fold-held ridge readout.
    y = np.array([list(dict.fromkeys(tr["model"])).index(m) for m in tr["model"]])
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    Xo = np.zeros((len(tr), X.shape[1]), dtype=np.float32)
    for i, sid in enumerate(ids):
        Xo[id2row[sid]] = X[i]
    prompts = tr["prompt_id"].values
    oof = np.zeros((len(tr), 18), dtype=np.float64)
    for f in range(5):
        trn, te = folds != f, folds == f
        # label-free group centring with text-inferred groups is not available
        # on the remote host; use plain centred ridge per fold.
        mu, sd = Xo[trn].mean(0), Xo[trn].std(0) + 1e-6
        A, B = (Xo[trn] - mu) / sd, (Xo[te] - mu) / sd
        W = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ np.eye(18)[y[trn]])
        oof[te] = B @ W
    out = ROOT / "assets/outputs/reader14b_oof.npy"
    tmp = out.with_suffix(".npy.tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, oof)
    tmp.replace(out)
    print("saved reader14b_oof.npy", out, flush=True)


if __name__ == "__main__":
    main()
