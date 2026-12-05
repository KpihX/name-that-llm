#!/usr/bin/env python3
"""Fold-held ridge readout on the HF reader14b Zt train features (remote host).

Zt is (2699, 40960) with NO id column; alignment to train.csv is assumed by row
order and VALIDATED by the resulting accuracy (chance ~= 0.056 if misaligned).
Builds a plain and a label-free group-centred readout per prompt-disjoint fold,
writes two atomic (2699,18) OOF matrices for canonical_gate.py.

Examples::

    >>> # .venv/bin/python tmp/431_reader14b_readout.py  # doctest: +SKIP
    fold0 plain=... centred=...
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import hstack

ROOT = Path("/tmp/ntl/ownadapter")
FEAT = Path("/tmp/ntl/reader14b/features.npz")
OUT = Path("/tmp/ntl/reader14b")


def k100_groups(texts: list[str]) -> list[np.ndarray]:
    """Label-free TF-IDF word+char average-linkage groups (verbatim tmp/257)."""
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                         strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                         sublinear_tf=True)
    M = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
    M = M.astype(np.float32)
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel() + 1e-9)
    Mn = M.multiply((1.0 / n)[:, None]).tocsr()
    S = (Mn @ Mn.T).toarray()
    D = np.clip(1.0 - S, 0.0, None)
    np.fill_diagonal(D, 0.0)
    lab = AgglomerativeClustering(n_clusters=100, metric="precomputed",
                                  linkage="average").fit_predict(D)
    return [np.where(lab == c)[0] for c in range(100)]


def main() -> None:
    """Build and score plain + centred fold-held readouts on Zt."""
    z = np.load(FEAT, allow_pickle=True)
    X = z["Zt"].astype(np.float64)
    train = pd.read_csv(ROOT / "train.csv")
    folds = np.load(ROOT / "folds.npy")
    classes = sorted(train["model"].unique().tolist())
    y = np.array([classes.index(m) for m in train["model"]])
    print("X", X.shape, "N", len(train), "classes", len(classes), flush=True)
    groups = k100_groups(train["text"].astype(str).tolist())

    for mode in ("plain", "centred"):
        oof = np.zeros((len(train), len(classes)), dtype=np.float64)
        for f in range(5):
            tr, te = folds != f, folds == f
            A = X[tr].copy()
            B = X[te].copy()
            if mode == "centred":
                for g in groups:
                    ii = g[g < len(train)]
                    A[ii] -= X[ii].mean(0)
                    B[ii] -= X[ii].mean(0)
            mu, sd = A.mean(0), A.std(0) + 1e-6
            As, Bs = (A - mu) / sd, (B - mu) / sd
            # Dual-form ridge: W = A.T @ (A @ A.T + lambda I)^-1 @ Y.
            # A @ A.T is (n_fit, n_fit) = 2160^2 ~= 37 MB, versus
            # A.T @ A = 40960^2 ~= 13 GB (which blew past the 80% RAM guard).
            Y = np.eye(len(classes))[y[tr]]
            U = As @ As.T + 1.0 * np.eye(As.shape[0])
            oof[te] = (Bs @ As.T) @ np.linalg.solve(U, Y)
            print(f"{mode} fold{f} argmax={float((oof[te].argmax(1) == y[te]).mean()):.4f}",
                  flush=True)
        p = OUT / f"reader14b_{mode}_oof.npy"
        t = p.with_suffix(".npy.tmp")
        with open(t, "wb") as fh:
            np.save(fh, oof)
        t.replace(p)
        print("saved", p, flush=True)


if __name__ == "__main__":
    main()
