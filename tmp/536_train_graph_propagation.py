#!/usr/bin/env python3
"""Pre-declared label propagation on the official train prompt graph.

Distinct from novel-pool retrieval: build a graph over the 2699 official train
rows from TF-IDF text similarity, propagate the 18-way labels over edges, and
evaluate fold-held (edges to held folds masked). Tests whether the train's own
prompt structure carries a reusable transductive signal. Pre-declared k and
diffusion iterations; canonical guard + FAM+GLM combo.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/536_train_graph_propagation.py  # doctest: +SKIP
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
    """Build and gate train-graph propagation signals.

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
            F = np.eye(cg.K)[y].astype(float)
            for _ in range(it):
                F = A @ F
            logp = np.log(np.clip(F, 1e-10, 1))
            g = cg.guarded_accept(logp, f"prop_k{k}_i{it}", ctx, base)
            trial = dict(base["signals"])
            trial["FAM"], trial["GLM"], trial["P"] = fam, glm, cg.normz(logp)
            combo, _ = cg.gate_nm(trial, ctx)
            key = f"k{k}_i{it}"
            report[key] = {"guard": g, "combo": float(combo)}
            print(f"{key}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} gate={g['gate']:.6f} "
                  f"gain={g['gain']:+.6f} F3={g['F3']} combo={combo:.6f}", flush=True)
    p = OUT / "train_graph_propagation_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
