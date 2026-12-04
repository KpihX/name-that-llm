#!/usr/bin/env python3
"""k2-sampled prior bias on both deployable bases and on inferred groups.

exp555 showed a bias derived from k=2-sampled predicted marginals improves
deployment k=2 BA by +0.011 on the zsum base, but never tested the stack base
or text-inferred groups. Unlike the ENS local best, this needs NO new Kaggle
runtime artifact: the kernel already has TF-IDF group inference. If it improves
both bases / inferred groups, it is a genuine v50 candidate.

Pre-declared gamma grid {0.25, 0.5, 0.75}; 64 fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/569_k2bias_dualbase.py  # doctest: +SKIP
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
GAMMAS = (0.25, 0.5, 0.75)


def main() -> None:
    """Compare all-row vs k2-sampled bias on both bases and inferred groups.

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
    y = ctx["y"]
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    gp = train.prompt_id.values
    oracle = [np.where(gp == p)[0] for p in dict.fromkeys(gp)]
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                         max_features=40000, sublinear_tf=True, min_df=2)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                         max_features=40000, sublinear_tf=True, min_df=2)
    X = sp.hstack([vw.fit_transform(train.text.astype(str)),
                   vc.fit_transform(train.text.astype(str))]).tocsr().astype(np.float32)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
    Xn = sp.diags(1 / norm) @ X
    sim = (Xn @ Xn.T).toarray()
    np.fill_diagonal(sim, 0)
    D = 1 - sim
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), method="average"),
                   150, criterion="maxclust")
    inferred = [np.where(lab == c)[0] for c in np.unique(lab)]
    report: dict[str, Any] = {}
    for bname, B in [("zsum", z), ("stack", sk)]:
        V = B + 0.02671 * fam + 0.07963 * glm
        allpc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / len(V)
        for gname, groups in [("oracle", oracle), ("inferred", inferred)]:
            counts = np.zeros(cg.K)
            for s in range(16):
                rng = np.random.default_rng(5000 + s)
                rows = np.concatenate([rng.choice(g, size=min(2, len(g)), replace=False)
                                       for g in groups])
                counts += np.bincount(V[rows].argmax(1), minlength=cg.K)
            k2pc = counts / counts.sum()
            for gamma in GAMMAS:
                vals = {}
                for kind, pc in [("allrow", allpc), ("k2sample", k2pc)]:
                    raw = -np.log(np.clip(pc, 1e-4, 1.0))
                    bias = gamma * (raw - raw.mean())
                    p = (V + bias[None, :]).argmax(1)
                    scores = []
                    for s in range(64):
                        rng = np.random.default_rng(20000 + s)
                        rows = np.concatenate([rng.choice(g, size=min(2, len(g)), replace=False)
                                               for g in groups])
                        scores.append(float(balanced_accuracy_score(y[rows], p[rows])))
                    vals[kind] = float(np.mean(scores))
                key = f"{bname}_{gname}_g{gamma}"
                report[key] = vals
                print(f"{key:32s} allrow={vals['allrow']:.6f} k2={vals['k2sample']:.6f} "
                      f"delta={vals['k2sample'] - vals['allrow']:+.6f}", flush=True)
    p = OUT / "k2bias_dualbase_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
