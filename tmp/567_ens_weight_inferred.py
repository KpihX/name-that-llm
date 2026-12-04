#!/usr/bin/env python3
"""Cross-fitted ENS weight choice on text-inferred groups (deployment regime).

exp566 showed the no-bias centered7 rule wins on inferred groups at k=120/150/
180 with a pre-declared w=0.10 chosen under oracle groups. This cross-fits the
weight: for each outer fold, choose w from a pre-declared grid on the other 4
folds using inferred groups restricted to those rows, then evaluate on the
held fold with inferred groups restricted to it. Group inference is label-free
(TF-IDF text only), so transductive use of all rows is legitimate.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/567_ens_weight_inferred.py  # doctest: +SKIP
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
GRID = (0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20)


def main() -> None:
    """Cross-fit ENS weight on inferred groups and evaluate held folds.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    ens = np.load(OUT / "centered7_ensemble_oof.npy")
    y, folds = ctx["y"], ctx["folds"]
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
    lab = fcluster(linkage(squareform(D, checks=False), method="average"),
                   150, criterion="maxclust")
    base = z + 0.02671 * fam + 0.07963 * glm

    def ba(idx: np.ndarray, w: float, seeds: int, start: int) -> float:
        p = (base + w * ens).argmax(1)
        groups = [np.where(lab[idx] == c)[0] for c in np.unique(lab[idx])]
        vals = []
        for s in range(seeds):
            rng = np.random.default_rng(start + s)
            rows = idx[np.concatenate([rng.choice(g, size=min(2, len(g)), replace=False)
                                       for g in groups])]
            vals.append(float(balanced_accuracy_score(y[rows], p[rows])))
        return float(np.mean(vals))

    report: dict[str, Any] = {"grid": list(GRID), "folds": {}}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        w = max(GRID, key=lambda ww: ba(tr, ww, 16, 1000 + 100 * f))
        r = {"w": w, "fit_ba": ba(tr, w, 16, 1000 + 100 * f),
             "held_w": ba(te, w, 64, 20000), "held_010": ba(te, 0.10, 64, 20000)}
        report["folds"][str(f)] = r
        print(f"fold{f}: w={w} held_w={r['held_w']:.6f} held_010={r['held_010']:.6f}",
              flush=True)
    report["mean_held_w"] = float(np.mean([v["held_w"] for v in report["folds"].values()]))
    report["mean_held_010"] = float(np.mean([v["held_010"] for v in report["folds"].values()]))
    print(f"mean held: crossfit_w={report['mean_held_w']:.6f} "
          f"fixed_010={report['mean_held_010']:.6f}", flush=True)
    p = OUT / "ens_weight_inferred_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
