#!/usr/bin/env python3
"""Fold-held head from the previously untested pablodiegoo stylometric feature table.

exp60/61 used a 163-feature typography set from a different source and found it
weak/non-additive. This uses the newly published 22-feature table (char/word/TTR/
line/heading/bullet/code/bold/em-dash statistics) from
`pablodiegoo/name-that-llm-stylometric-family-audit-priors`, aligns it by id,
fits a balanced LogisticRegression with the canonical prompt-disjoint folds,
and gates the resulting probabilities against the deployable pairs.
Pre-declared C grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/568_prism_stylo_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
CS = (0.1, 1.0, 10.0)


def main() -> None:
    """Fit the fold-held stylometric head and gate it.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    feat = pd.read_csv("/tmp/opencode/newdata/prism/ntl_train_stylometric_features.csv")
    drop = {"id", "prompt_id", "model", "model_family"}
    cols = [c for c in feat.columns if c not in drop and pd.api.types.is_numeric_dtype(feat[c])]
    mp = {str(x): i for i, x in enumerate(train.id.astype(str))}
    X = np.zeros((len(train), len(cols)))
    for idx, row in zip(feat.id.astype(str), feat[cols].to_numpy(dtype=float), strict=True):
        i = mp.get(idx)
        if i is not None:
            X[i] = row
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {"n_features": len(cols), "features": cols, "cs": {}}
    best_c, best_score = 1.0, -1.0
    for c in CS:
        oof = np.zeros((len(train), cg.K))
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
            clf.fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))
        s = float((oof.argmax(1) == y).mean())
        report["cs"][str(c)] = s
        if s > best_score:
            best_c, best_score = c, s
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000).fit(sc.transform(X), y)
    full = clf.predict_proba(sc.transform(X))
    np.save(OUT / "prism_stylo_full_probs.npy", full)
    g = cg.guarded_accept(cg.normz(np.log(np.clip(full, 1e-9, 1))), "prism_stylo", ctx, bctx)
    report["best_c"] = best_c
    report["guard"] = {k: (float(v) if isinstance(v, float) else v) for k, v in g.items()
                       if k in ("outer0", "corr", "gain", "F1", "F2", "F3", "all_guards_pass")}
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    glmb = cg.normz(np.load(OUT / "glm_folded_bias_oof.npy"))
    sig = cg.normz(np.log(np.clip(full, 1e-9, 1)))
    for label, G in [("v48", glm), ("v49", glmb)]:
        t = dict(bctx["signals"])
        t["FAM"], t["GLM"], t["STY"] = fam, G, sig
        gate, _ = cg.gate_nm(t, ctx)
        report[f"gate_{label}+sty"] = float(gate)
    print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2), flush=True)
    p = OUT / "prism_stylo_head_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
