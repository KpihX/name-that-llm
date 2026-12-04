#!/usr/bin/env python3
"""Fold-held signal trained on the 24 443-row matched_clean corpus + official fit rows.

All prior work used matched_clean as a CONTAMINATED EVAL proxy (its rows overlap
the prefit pool). This script uses it strictly as TRAINING data: for each
prompt-disjoint utkarsh fold, fit a TF-IDF (word+char) + LinearSVC on the
24 443 labeled external rows plus the 2160 official rows outside the fold, and
predict the held fold. No held-fold labels enter the fit; zero exact train-text
overlap was verified. Produces a (2699,18) log-prob OOF for the canonical gate.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('m', 'tmp/394_matched_clean_train_oof.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"


def main() -> None:
    """Build the fold-held matched-clean-trained OOF and gate it.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    ext = pd.read_parquet(ROOT / "assets" / "inputs" / "matched_clean" / "nlm_matched_clean.parquet")
    train = ctx["train"]
    folds = ctx["folds"]
    y = ctx["y"]
    labels = list(cg.CLASSES)
    ext_y = np.array([labels.index(m) for m in ext["model"]])
    ext_text = ext["text"].astype(str).tolist()
    off_text = train["text"].astype(str).tolist()
    oof = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        texts = [off_text[i] for i in tr] + ext_text
        yy = np.concatenate([y[tr], ext_y])
        wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=120000)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=120000)
        X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
        clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=3000).fit(X, yy)
        Xe = hstack([wv.transform([off_text[i] for i in te]), cv.transform([off_text[i] for i in te])]).tocsr()
        oof[te] = log_softmax(clf.decision_function(Xe), axis=1)
        print(f"fold{f} n={len(te)} argmax={(oof[te].argmax(1) == y[te]).mean():.6f}", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("non-finite OOF")
    dest = OUT / "matched_clean_train_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, oof)
    t.replace(dest)
    guard = cg.guarded_accept(oof, "matched_clean_train")
    print(json.dumps(guard, indent=2), flush=True)
    meta = OUT / "matched_clean_train_meta.json"
    mt = meta.with_suffix(".json.tmp")
    mt.write_text(
        json.dumps(
            {
                "source": "matched_clean 24443 labeled rows + official fit rows, TF-IDF word+char + LinearSVC C=0.5 balanced",
                "guard": guard,
            },
            indent=2,
        )
        + "\n"
    )
    mt.replace(meta)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
