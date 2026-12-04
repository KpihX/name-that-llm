#!/usr/bin/env python3
"""Pre-declared maximin (worst-base-robust) FAM/GLM weight search, cross-fitted.

v49's decision layer is calibrated on the zsum base and its gain does not
transfer to the stack base — the documented base-fidelity gap that likely
explains why v43/v44 scored below BASELINE despite higher CV. This searches
for FAM / bias-folded-GLM weights that maximize the WORST of the two bases'
k=2 balanced accuracy, with weights fitted on 4 folds and evaluated on the 5th
(so the evaluation fold never contributes to the fit). If a robust weight
vector beats the deployed (0.02671, 0.07963) on the worst base without
collapsing either, it is a deployable candidate; otherwise the gap is
structural and further decision-layer tuning is futile.

Pre-declared: w_F, w_G on a 13x13 grid in [0, 0.30] step 0.025; 8 k=2 seeds
for the fit objective, 16 fresh seeds (8000-8015) for held-fold evaluation.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/558_maximin_weights.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import itertools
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
GRID = [0.025 * i for i in range(13)]
FIT_SEEDS = range(8)
EVAL_SEEDS = range(8000, 8016)
DEPLOYED = (0.02671, 0.07963)


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def k2_ba(base: np.ndarray, fam: np.ndarray, glm: np.ndarray, y: np.ndarray,
          groups: list[np.ndarray], pos: dict[int, int], wf: float, wg: float,
          seeds: range, m321: Any) -> float:
    """Compute k=2 balanced accuracy for a weighted score on one base.

    Args:
        base: (n, 18) base logits for the evaluated rows.
        fam: (n, 18) normalized FAM signal for the evaluated rows.
        glm: (n, 18) normalized bias-folded GLM signal for the evaluated rows.
        y: (n,) integer labels for the evaluated rows.
        groups: list of prompt-group index arrays (indices into ``pos``).
        pos: mapping from global row id to local index in the arrays.
        wf: FAM weight.
        wg: bias-folded GLM weight.
        seeds: random seeds for k=2 sampling.
        m321: module providing ``sample_k``.

    Returns:
        Mean k=2 balanced accuracy over ``seeds``.

    Examples::

        >>> k2_ba(base, fam, glm, y, groups, pos, 0.02, 0.08, range(8), m321)  # doctest: +SKIP
        0.7412
    """
    pred = (base + wf * fam + wg * glm).argmax(1)
    vals: list[float] = []
    for s in seeds:
        rows = m321.sample_k(groups, s, 2)
        local = np.array([pos[int(rr)] for rr in rows])
        vals.append(float(balanced_accuracy_score(y[local], pred[local])))
    return float(np.mean(vals))


def main() -> None:
    """Fit worst-base-robust weights on 4 folds, evaluate on the 5th.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_558", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_folded_bias_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    bases = {"zsum": z, "stack": sk}
    report: dict[str, Any] = {"deployed": list(DEPLOYED), "folds": {}}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        groups = m321.k_groups(tr, ctx, 2)
        pos = {int(gg): i for i, gg in enumerate(tr)}
        best, best_w = -1.0, DEPLOYED
        for wf, wg in itertools.product(GRID, GRID):
            worst = min(
                k2_ba(B[tr], fam[tr], glm[tr], y[tr], groups, pos, wf, wg, FIT_SEEDS, m321)
                for B in bases.values()
            )
            if worst > best:
                best, best_w = worst, (wf, wg)
        te_groups = m321.k_groups(te, ctx, 2)
        te_pos = {int(gg): i for i, gg in enumerate(te)}
        held = {}
        for label, w in [("robust", best_w), ("deployed", DEPLOYED)]:
            held[label] = {
                name: k2_ba(B[te], fam[te], glm[te], y[te], te_groups, te_pos,
                            w[0], w[1], EVAL_SEEDS, m321)
                for name, B in bases.items()
            }
        worst_held = {label: min(v.values()) for label, v in held.items()}
        report["folds"][str(f)] = {
            "fit_worst": float(best), "robust_w": list(best_w),
            "held": held, "held_worst": worst_held,
        }
        print(f"fold{f}: w={best_w} fit_worst={best:.6f} "
              f"held robust={worst_held['robust']:.6f} deployed={worst_held['deployed']:.6f}",
              flush=True)
    robust_mean = float(np.mean([v["held_worst"]["robust"] for v in report["folds"].values()]))
    deployed_mean = float(np.mean([v["held_worst"]["deployed"] for v in report["folds"].values()]))
    report["mean_held_worst"] = {"robust": robust_mean, "deployed": deployed_mean,
                                  "delta": robust_mean - deployed_mean}
    print(f"mean held worst: robust={robust_mean:.6f} deployed={deployed_mean:.6f} "
          f"delta={robust_mean - deployed_mean:+.6f}", flush=True)
    p = OUT / "maximin_weights_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
