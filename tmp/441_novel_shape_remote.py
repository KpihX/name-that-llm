#!/usr/bin/env python3
"""Remote half of exp441: fold-held TF-IDF shape head on the novel pool.

Produces ONLY the (2699,18) log-softmax OOF; the canonical guard is computed
locally after copy-back so the remote host needs no canonical_gate assets.
Pre-declared: char_wb(2,5) + word(1,1), LinearSVC C=0.5 balanced, 5 folds.

Examples::

    >>> OMP_NUM_THREADS=1 python tmp/441_novel_shape_remote.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
OUT = Path("/tmp/ntl/ntl441/out")
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
C2I = {c: i for i, c in enumerate(CLASSES)}


def atomic(obj: dict[str, Any]) -> None:
    """Persist the meta atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "441_remote_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit five fold-held shape heads and write the OOF atomically.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    pool = pd.read_parquet(ROOT / "novel_pool.parquet", columns=["text", "model"])
    pool = pool[pool["model"].isin(C2I)]
    all_text = list(train["text"].astype(str)) + list(pool["text"].astype(str))
    y = np.array([C2I[m] for m in train["model"]])
    pool_y = np.array([C2I[m] for m in pool["model"]])
    oof = np.zeros((len(train), 18), dtype=float)
    meta: dict[str, Any] = {"pool_rows": len(pool), "folds": {}}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        fit_text = [all_text[i] for i in tr] + list(pool["text"].astype(str))
        fit_y = np.concatenate([y[tr], pool_y])
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                             max_features=150_000, sublinear_tf=True)
        cw = TfidfVectorizer(analyzer="word", ngram_range=(1, 1),
                             token_pattern=r"[A-Za-z]+", min_df=3,
                             max_features=50_000, sublinear_tf=True)
        xtr = hstack([cv.fit_transform(fit_text), cw.fit_transform(fit_text)], format="csr")
        clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=42)
        clf.fit(xtr, fit_y)
        xte = hstack([
            cv.transform([all_text[i] for i in te]),
            cw.transform([all_text[i] for i in te]),
        ], format="csr")
        s = clf.decision_function(xte)
        oof[te] = log_softmax(s, axis=1)
        meta["folds"][str(f)] = {"rows": len(te), "acc": float((s.argmax(1) == y[te]).mean())}
        print(f"fold{f} acc={meta['folds'][str(f)]['acc']:.4f}", flush=True)
        part = OUT / "441_oof.partial.npy"
        with part.open("wb") as fh:
            np.save(fh, oof)
    path = OUT / "441_oof.npy"
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, oof)
    tmp.replace(path)
    atomic(meta)


if __name__ == "__main__":
    main()
