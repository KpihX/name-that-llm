#!/usr/bin/env python3
"""Novel-pool typography/function-word head, fold-held, canonical gate.

exp61 tested 163 typography/function-word features trained on the OLD pool and
found them weak and non-additive. The 103,369-row novel pool is a completely
different (much larger, different generation sources) training corpus that has
never been used for this feature family. Pre-declared: char_wb(2,5) + word(1,1),
LinearSVC C=0.5 balanced, 5 prompt-disjoint folds, log_softmax output.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/441_novel_shape_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402


def atomic(obj: dict[str, Any]) -> None:
    """Write the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "novel_shape_head_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit the fold-held shape head and gate it.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    pool_path = ROOT / "novel_pool.parquet"
    if not pool_path.exists():
        pool_path = Path("/tmp/opencode/newdata/412/novel_pool.parquet")
    pool = pd.read_parquet(pool_path, columns=["text", "model"])
    classes = list(cg.CLASSES)
    pool = pool[pool["model"].isin(classes)]
    all_text = list(train["text"].astype(str)) + list(pool["text"].astype(str))
    y = ctx["y"]
    folds = ctx["folds"]
    pool_y = np.array([classes.index(m) for m in pool["model"]])
    n_off = len(train)
    meta: dict[str, Any] = {"ref": cg.REF, "pool_rows": len(pool), "folds": {}}
    oof = np.zeros((n_off, cg.K), dtype=float)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        fit_text = [all_text[i] for i in tr] + list(pool["text"].astype(str))
        fit_y = np.concatenate([y[tr], pool_y])
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                             max_features=150_000, sublinear_tf=True)
        cw = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), token_pattern=r"[A-Za-z]+",
                             min_df=3, max_features=50_000, sublinear_tf=True)
        xtr = hstack([cv.fit_transform(fit_text), cw.fit_transform(fit_text)], format="csr")
        clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=42)
        clf.fit(xtr, fit_y)
        xte = hstack([cv.transform([all_text[i] for i in te]),
                      cw.transform([all_text[i] for i in te])], format="csr")
        s = clf.decision_function(xte)
        oof[te] = log_softmax(s, axis=1)
        meta["folds"][str(f)] = {"rows": len(te), "acc": float((s.argmax(1) == y[te]).mean())}
        print(f"fold{f} acc={meta['folds'][str(f)]['acc']:.4f}", flush=True)
    path = OUT / "441_novel_shape_oof.npy"
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, oof)
    tmp.replace(path)
    g = cg.guarded_accept(oof, "novel_shape", ctx, base)
    meta["guard"] = g
    atomic(meta)
    print(json.dumps(g, indent=2))


if __name__ == "__main__":
    main()
