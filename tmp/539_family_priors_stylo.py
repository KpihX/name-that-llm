#!/usr/bin/env python3
"""Pre-declared gate of the unmined family_priors stylometric feature set.

`assets/inputs/family_priors/ntl_train_stylometric_features.parquet` = 2699x25
with id, prompt_id, model, model_family + 21 stylometric features. Not previously
gated. Fit a fold-held 18-way LR on the numeric features, gate canonically.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/539_family_priors_stylo.py  # doctest: +SKIP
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
CS = (0.01, 0.1, 1.0)


def main() -> None:
    """Gate family_priors stylometric OOFs.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    d = pd.read_parquet(ROOT / "assets/inputs/family_priors/ntl_train_stylometric_features.parquet")
    assert len(d) == ctx["N"]
    assert set(d["id"].astype(str)) == set(ctx["train"]["id"].astype(str))
    numeric = [c for c in d.columns if c not in ("id", "prompt_id", "model", "model_family")]
    X = np.asarray(d[numeric].apply(pd.to_numeric, errors="coerce").fillna(0), dtype=float)
    order = [int(np.where(ctx["train"]["id"].astype(str).to_numpy() == str(t))[0][0]) for t in d["id"]]
    XX = np.zeros_like(X)
    XX[order] = X
    y, folds = ctx["y"], ctx["folds"]
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    report: dict[str, Any] = {}
    for C in CS:
        logp = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            sc = StandardScaler().fit(XX[tr])
            model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=0)
            model.fit(sc.transform(XX[tr]), y[tr])
            logp[te] = np.log(np.clip(model.predict_proba(sc.transform(XX[te])), 1e-10, 1))
        g = cg.guarded_accept(logp, f"fpriors_C{C}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["FP"] = fam, glm, cg.normz(logp)
        combo, _ = cg.gate_nm(trial, ctx)
        key = f"C{C}"
        report[key] = {"guard": g, "combo": float(combo)}
        print(f"{key}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} gate={g['gate']:.6f} "
              f"gain={g['gain']:+.6f} F3={g['F3']} combo={combo:.6f}", flush=True)
    p = OUT / "family_priors_stylo_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
