#!/usr/bin/env python3
"""Cross-fitted Ridge distillation of the corrected centered7 ENS signal.

The feasibility audit claimed a Ridge head over existing runtime logits
(12 base signals + FAM + GLM) can partially reproduce the permutation-
corrected centered7 ENS (assets/outputs/centered7_ensemble_cls_oof.npy)
without adding any Kaggle dataset. This independently cross-fits that head,
gates the result, and writes an artifact. Pre-declared alpha/weight grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/572_distill_head.py  # doctest: +SKIP
    alpha=10.0 w=0.10 gate=0.77xxxx
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
ALPHAS = (1.0, 10.0, 100.0)
WEIGHTS = (0.05, 0.10, 0.20)


def main() -> None:
    """Fit and gate the deployable distillation head.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    b = cg.baseline(ctx)
    ens = cg.normz(np.load(OUT / "centered7_ensemble_cls_oof.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    X = np.concatenate([cg.normz(b["signals"][k]) for k in sorted(b["signals"])]
                       + [fam, glm], axis=1)
    folds = ctx["folds"]
    report: dict[str, Any] = {"alphas": list(ALPHAS), "weights": list(WEIGHTS)}
    for alpha in ALPHAS:
        pred = np.zeros_like(ens)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            mdl = Ridge(alpha=alpha).fit(X[tr], ens[tr])
            pred[te] = mdl.predict(X[te])
        corr = float(np.corrcoef(pred.ravel(), ens.ravel())[0, 1])
        for w in WEIGHTS:
            sig = cg.normz(pred)
            g = cg.guarded_accept(sig, f"distill_a{alpha}_w{w}", ctx, b)
            t = dict(b["signals"])
            t["FAM"], t["GLM"], t["DIST"] = fam, glm, sig
            gate, _ = cg.gate_nm(t, ctx)
            key = f"a{alpha}_w{w}"
            report[key] = {"corr": corr, "guards": bool(g["all_guards_pass"]),
                           "F3": float(g["gain"]), "gate": float(gate)}
            print(f"{key:12s} corr={corr:.4f} guards={g['all_guards_pass']} "
                  f"F3={g['gain']:+.5f} gate={gate:.6f}", flush=True)
    p = OUT / "distill_head_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
