#!/usr/bin/env python3
"""Leak-free label propagation: held-fold labels masked from the seed matrix.

tmp/536's k10_i2 gained +0.0149 but used ALL y labels (including held-fold) as
propagation seeds — leakage. This masks held-fold labels so ONLY fit-fold labels
seed diffusion, matching the test regime (train labels available, test unlabeled).
Pre-declared k∈{10,30}, iters∈{2,5}; canonical guard + FAM+GLM.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/537_train_graph_masked.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
KS = (10, 30)
ITERS = (2, 5)


def main() -> None:
    """Build and gate leak-free propagation signals.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y, folds = ctx["y"], ctx["folds"]
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts)
    X = normalize(X)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    report: dict[str, Any] = {}
    for k in KS:
        A = np.zeros_like(S)
        for i in range(len(S)):
            top = np.argsort(-S[i])[:k]
            A[i, top] = S[i, top]
        A = normalize(A)
        for it in ITERS:
            logp = np.zeros((ctx["N"], cg.K), dtype=float)
            for f in range(5):
                te = np.where(folds == f)[0]
                seed = np.zeros((ctx["N"], cg.K), dtype=float)
                seed[np.where(folds != f)[0], y[folds != f]] = 1.0
                F = seed.copy()
                for _ in range(it):
                    F = A @ F
                logp[te] = np.log(np.clip(F[te], 1e-10, 1))
            g = cg.guarded_accept(logp, f"pmask_k{k}_i{it}", ctx, base)
            trial = dict(base["signals"])
            trial["FAM"], trial["GLM"], trial["P"] = fam, glm, cg.normz(logp)
            combo, _ = cg.gate_nm(trial, ctx)
            key = f"k{k}_i{it}"
            report[key] = {"guard": g, "combo": float(combo)}
            print(f"{key}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} gate={g['gate']:.6f} "
                  f"gain={g['gain']:+.6f} F3={g['F3']} combo={combo:.6f}", flush=True)
    p = OUT / "train_graph_masked_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
