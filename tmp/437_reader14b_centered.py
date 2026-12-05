#!/usr/bin/env python3
"""Fold-held ridge readout on reader14b Zt WITH label-free group centring.

Fixes the §178 bug: the old script indexed the FIT-only matrix A with
full-row group indices. Here centring is applied to the FULL X first (label-free
group means from text-inferred k=100 groups), then the fold split is taken.
Dual-form ridge keeps RAM ~1.2 GB (primal A.T@A would be 13 GB).

Examples::

    >>> # .venv/bin/python tmp/437_reader14b_centered.py  # doctest: +SKIP
    centred fold0 argmax=...
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path("/tmp/ntl/ownadapter")
FEAT = Path("/tmp/ntl/reader14b/features.npz")
OUT = Path("/tmp/ntl/reader14b")


def text_groups(texts: list[str], k: int = 100) -> list[np.ndarray]:
    """Label-free TF-IDF word+char average-linkage groups (verbatim tmp/257)."""
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                         strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                         sublinear_tf=True)
    M = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr().astype(np.float32)
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel() + 1e-9)
    Mn = M.multiply((1.0 / n)[:, None]).tocsr()
    S = (Mn @ Mn.T).toarray()
    D = np.clip(1.0 - S, 0.0, None)
    np.fill_diagonal(D, 0.0)
    lab = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                  linkage="average").fit_predict(D)
    return [np.where(lab == c)[0] for c in range(k)]


def main() -> None:
    """Build centred fold-held OOF and save atomically."""
    z = np.load(FEAT, allow_pickle=True)
    X = z["Zt"].astype(np.float64)
    train = pd.read_csv(ROOT / "train.csv")
    folds = np.load(ROOT / "folds.npy")
    classes = sorted(train["model"].unique().tolist())
    y = np.array([classes.index(m) for m in train["model"]])
    print("X", X.shape, "N", len(train), flush=True)

    groups = text_groups(train["text"].astype(str).tolist(), 100)
    Xc = X.copy()
    for g in groups:
        Xc[g] -= X[g].mean(0)   # label-free: subtract full-group train feature mean

    oof = np.zeros((len(train), len(classes)), dtype=np.float64)
    for f in range(5):
        tr, te = folds != f, folds == f
        mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
        As, Bs = (Xc[tr] - mu) / sd, (Xc[te] - mu) / sd
        Y = np.eye(len(classes))[y[tr]]
        U = As @ As.T + 1.0 * np.eye(As.shape[0])
        oof[te] = (Bs @ As.T) @ np.linalg.solve(U, Y)
        print(f"centred fold{f} argmax={float((oof[te].argmax(1) == y[te]).mean()):.4f}",
              flush=True)
    p = OUT / "reader14b_centred_oof.npy"
    t = p.with_suffix(".npy.tmp")
    with open(t, "wb") as fh:
        np.save(fh, oof)
    t.replace(p)
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
