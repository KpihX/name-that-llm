#!/usr/bin/env python3
"""Smoke-test v45's runtime novel-head recipe on local data with official folds.

Replays the exact TF-IDF word(1,2)+char_wb(3,5) max_features=100000 per view +
LinearSVC C=0.5 balanced recipe on ONE fold (fold 0 held out), verifies finite
18-way scores and that the bounded blend produces plausible z magnitudes. This is
a mechanism check, not a new gate result (the leak-free OOF is 456_combined).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/458_smoke_v45_cell.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
C2I = {c: i for i, c in enumerate(CLASSES)}


def md5(t: str) -> str:
    """Normalised MD5.

    Args:
        t: raw text.

    Returns:
        Hex digest.

    Examples::

        >>> len(md5('A  b')) == 32
        True
    """
    import hashlib

    return hashlib.md5(re.sub(r"\s+", " ", str(t).strip().lower()).encode()).hexdigest()


def main() -> None:
    """Replay the v45 runtime recipe on one fold.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    pool = pd.read_parquet("/tmp/opencode/newdata/412/novel_pool.parquet", columns=["text", "model"])
    banned = {md5(t) for t in pd.concat([
        train["text"],
        pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet", columns=["text"])["text"],
    ])}
    pool = pool[pool["model"].isin(C2I)]
    pool = pool[~pool["text"].map(lambda t: md5(t) in banned)]
    tr = np.where(folds != 0)[0]
    te = np.where(folds == 0)[0]
    fit_text = list(train["text"].astype(str)[tr]) + list(pool["text"].astype(str))
    fit_y = np.array([C2I[m] for m in train["model"][tr]] + [C2I[m] for m in pool["model"]])
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                         sublinear_tf=True, strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                         max_features=100000, sublinear_tf=True)
    X = hstack([wv.fit_transform(fit_text), cv.fit_transform(fit_text)], format="csr")
    clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=42)
    clf.fit(X, fit_y)
    Xt = hstack([wv.transform(train["text"].astype(str)[te]),
                 cv.transform(train["text"].astype(str)[te])], format="csr")
    s = clf.decision_function(Xt)
    assert s.shape == (len(te), 18) and np.isfinite(s).all()
    z = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-6)
    report: dict[str, Any] = {
        "status": "PASS",
        "novel_rows": int(len(pool)),
        "fit_rows": int(len(fit_text)),
        "scores_shape": list(s.shape),
        "z_abs_max": float(np.abs(z).max()),
        "fold0_argmax_acc": float((s.argmax(1) == np.array([C2I[m] for m in train["model"][te]])).mean()),
        "note": "mechanism smoke only; leak-free gate is 456_combined_deploy_oof.npy",
    }
    (OUT / "v45_cell_smoke_meta.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
