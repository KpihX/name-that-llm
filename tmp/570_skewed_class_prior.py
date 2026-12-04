#!/usr/bin/env python3
"""Robustness of deployable rules under skewed hidden-test class priors.

All local k=2 proxies sample train's balanced 18-way factorial (150 prompts x
18 models). The hidden test has unequal per-model counts, and the competition
README notes the public/private class mix differs. This simulates that shift by
sampling rows with Dirichlet-skewed class probabilities and scoring balanced
accuracy on each sample. Pre-declared alpha grid; no fitting on sampled rows.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/570_skewed_class_prior.py  # doctest: +SKIP
    alpha=0.10 v49=0.7xxxxx v48_ens=0.7xxxxx ens_only=0.7xxxxx
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
ALPHAS = (0.05, 0.1, 0.5, 1.0, 10.0)
N_SEEDS = 128


def main() -> None:
    """Score deployable rules under Dirichlet-skewed class sampling.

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
    glmb = cg.normz(np.load(OUT / "glm_folded_bias_oof.npy"))
    ens = np.load(OUT / "centered7_ensemble_oof.npy")
    y = ctx["y"]
    rules = {
        "v49": (z + 0.02671 * fam + 0.07963 * glmb).argmax(1),
        "v48": (z + 0.02671 * fam + 0.07963 * glm).argmax(1),
        "v48_ens": (z + 0.02671 * fam + 0.07963 * glm + 0.10 * ens).argmax(1),
        "v49_ens": (z + 0.02671 * fam + 0.07963 * glmb + 0.10 * ens).argmax(1),
    }
    report: dict[str, Any] = {}
    for alpha in ALPHAS:
        vals = {name: [] for name in rules}
        for s in range(N_SEEDS):
            rng = np.random.default_rng(9000 + s)
            probs = rng.dirichlet(np.full(cg.K, alpha))
            rows = rng.choice(ctx["N"], size=600, p=probs[y] / probs[y].sum())
            for name, pred in rules.items():
                vals[name].append(float(balanced_accuracy_score(y[rows], pred[rows])))
        report[str(alpha)] = {name: float(np.mean(v)) for name, v in vals.items()}
        print(f"alpha={alpha:5.2f} " + " ".join(f"{n}={np.mean(v):.6f}" for n, v in vals.items()),
              flush=True)
    p = OUT / "skewed_class_prior_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
