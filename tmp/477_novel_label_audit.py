#!/usr/bin/env python3
"""Audit per-source label consistency in the novel pool via a fold-held probe.

exp449 suggested the 0.48→0.28 collapse of novel-trained encoders on official
prompts may be label noise/source mix rather than the training objective. This
light CPU probe fits TF-IDF word(1,2)+char_wb(3,5)+SGD on each stage1 pool source
and evaluates on official FIT rows with prompt-grouped k=2 (outer folds held out
from the fit via the standard utkarsh split). Pre-declared, no tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/477_novel_label_audit.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def md5(t: str) -> str:
    """Normalised MD5.

    Args:
        t: text.

    Returns:
        hex digest.

    Examples::

        >>> len(md5('a')) == 32
        True
    """
    import hashlib

    return hashlib.md5(re.sub(r"\s+", " ", str(t).strip().lower()).encode()).hexdigest()


def atomic(obj: dict[str, Any]) -> None:
    """Write the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "novel_label_audit_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit per-source fold-held probes and evaluate on official outer rows.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.path.insert(0, str(ROOT / "scripts"))
    import canonical_gate as cg

    ctx = cg.context()
    classes = list(cg.CLASSES)
    c2i = {c: i for i, c in enumerate(classes)}
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    union = pd.read_parquet("/tmp/opencode/newdata/412/novel_pool.parquet",
                            columns=["text", "model", "source"])
    blocked = {md5(t) for t in train["text"]}
    pool = union[union["model"].isin(c2i)].copy()
    pool = pool[~pool["text"].map(lambda t: md5(t) in blocked)]
    report: dict[str, Any] = {"ref": cg.REF, "sources": {}, "note": "fold-held official k=2 probe"}
    for source in sorted(pool["source"].unique()):
        sub = pool[pool["source"] == source]
        if len(sub) < 1000:
            continue
        tr_idx = np.where(ctx["folds"] != 0)[0]
        te_idx = np.where(ctx["folds"] == 0)[0]
        texts = [str(train["text"][i]) for i in tr_idx] + list(sub["text"].astype(str))
        y = np.array([c2i[str(train["model"][i])] for i in tr_idx] + [c2i[m] for m in sub["model"]])
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                             sublinear_tf=True, strip_accents="unicode")
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                             max_features=150_000, sublinear_tf=True)
        X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)], format="csr")
        clf = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=12,
                            average=True, random_state=0)
        clf.fit(X, y)
        Xte = hstack([wv.transform([str(train["text"][i]) for i in te_idx]),
                      cv.transform([str(train["text"][i]) for i in te_idx])], format="csr")
        pred = clf.predict(Xte)
        yte = np.array([c2i[str(train["model"][i])] for i in te_idx])
        report["sources"][str(source)] = {
            "rows": int(len(sub)),
            "outer0_acc": float((pred == yte).mean()),
        }
        print(source, len(sub), round(report["sources"][str(source)]["outer0_acc"], 4), flush=True)
    atomic(report)


if __name__ == "__main__":
    main()
