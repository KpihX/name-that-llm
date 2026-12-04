#!/usr/bin/env python3
"""Deployment check with TEXT-INFERRED groups (the real test has no prompt_id).

Every k=2 proxy so far used oracle ``prompt_id`` groups. The hidden test only
has ``id,text``, so groups must be inferred. This rebuilds TF-IDF word+char
cosine + average-linkage groups (tmp/87 recipe) on the 2699 official rows and
scores the deployable rules with min(2,len) sampling per inferred group, for
k in {120, 150, 180}. It compares v48, v49, and the centered7-ensemble rule.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/566_inferred_groups_deploy.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
KS = (120, 150, 180)


def runtime_bias(v: np.ndarray, gamma: float) -> np.ndarray:
    """Derive a mean-centered label-free prior bias from logits.

    Args:
        v: (n, 18) deployment logits.
        gamma: bias strength (0 disables).

    Returns:
        (18,) bias vector.

    Examples::

        >>> runtime_bias(np.zeros((10, 18)), 0.0).shape
        (18,)
    """
    if gamma == 0.0:
        return np.zeros(v.shape[1])
    pc = np.bincount(v.argmax(1), minlength=v.shape[1]).astype(float) / len(v)
    raw = -np.log(np.clip(pc, 1e-4, 1.0))
    return gamma * (raw - raw.mean())


def main() -> None:
    """Score deployable rules on text-inferred prompt groups.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    ens = np.load(OUT / "centered7_ensemble_oof.npy")
    y = ctx["y"]
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    texts = train["text"].astype(str).tolist()
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                         max_features=40000, sublinear_tf=True, min_df=2)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                         max_features=40000, sublinear_tf=True, min_df=2)
    X = sp.hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr().astype(np.float32)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
    Xn = sp.diags(1 / norm) @ X
    sim = (Xn @ Xn.T).toarray()
    np.fill_diagonal(sim, 0)
    D = 1 - sim
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    rules = {
        "v48": (z, fam, glm, 0.0, 0.0),
        "v49": (z, fam, glm, 0.5, 0.0),
        "v49_ens": (z, fam, glm, 0.5, 0.10),
        "v48_ens": (z, fam, glm, 0.0, 0.10),
        "stack_v48_ens": (sk, fam, glm, 0.0, 0.10),
    }
    report: dict[str, Any] = {}
    for k in KS:
        lab = fcluster(Z, k, criterion="maxclust")
        groups = [np.where(lab == c)[0] for c in np.unique(lab)]
        row = {}
        for name, (B, F, G, gamma, wens) in rules.items():
            V = B + 0.02671 * F + 0.07963 * G + wens * ens
            p = (V + runtime_bias(V, gamma)[None, :]).argmax(1)
            vals = []
            for s in range(64):
                rng = np.random.default_rng(20000 + s)
                rows = np.concatenate([rng.choice(g, size=min(2, len(g)), replace=False)
                                       for g in groups])
                vals.append(float(balanced_accuracy_score(y[rows], p[rows])))
            row[name] = float(np.mean(vals))
        report[f"k{k}"] = row
        print(f"k={k}: " + " ".join(f"{n}={v:.6f}" for n, v in row.items()), flush=True)
    p = OUT / "inferred_groups_deploy_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
