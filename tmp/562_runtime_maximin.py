#!/usr/bin/env python3
"""Cross-fitted joint search: fixed weights x runtime prior-bias strength.

exp558 fitted worst-base-robust weights with a fixed bias; exp561 showed the
deployed bias is derived at RUNTIME from the evaluated set's own marginal.
This jointly searches (w_FAM, w_GLM, gamma) on 4 folds by worst-base k=2 BA,
deriving bias from the FIT rows for the fit objective and from the HELD rows for
the held evaluation (faithful deployment), then reports held-fold worst-base
BA against the fixed deployed rule (0.02671/0.07963, gamma=0.5).

Pre-declared grids: w_F, w_G in {0, 0.025, ..., 0.30}; gamma in
{0, 0.25, 0.5, 0.75}; 8 fit seeds, 16 fresh held seeds (8000-8015).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/562_runtime_maximin.py  # doctest: +SKIP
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
GAMMAS = (0.0, 0.25, 0.5, 0.75)
FIT_SEEDS = range(8)
EVAL_SEEDS = range(8000, 8016)
DEPLOYED = (0.02671, 0.07963, 0.5)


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


def runtime_bias(v: np.ndarray, gamma: float) -> np.ndarray:
    """Derive the label-free class-prior bias from a set's own logits.

    Args:
        v: (n, 18) deployment-mix logits.
        gamma: prior-bias strength (0 disables).

    Returns:
        (18,) mean-centered bias vector.

    Examples::

        >>> runtime_bias(np.zeros((10, 18)), 0.5).shape
        (18,)
    """
    if gamma == 0.0:
        return np.zeros(v.shape[1])
    pc = np.bincount(v.argmax(1), minlength=v.shape[1]).astype(float) / len(v)
    raw = -np.log(np.clip(pc, 1e-4, 1.0))
    return gamma * (raw - raw.mean())


def k2_ba(v: np.ndarray, y: np.ndarray, groups: list[np.ndarray],
          pos: dict[int, int], seeds: range, m321: Any) -> float:
    """Mean k=2 balanced accuracy of argmax on fixed logits.

    Args:
        v: (n, 18) logits.
        y: (n,) labels.
        groups: prompt-group index arrays.
        pos: global-row to local-index map.
        seeds: k=2 sample seeds.
        m321: sampling helper module.

    Returns:
        Mean k=2 balanced accuracy.

    Examples::

        >>> k2_ba(v, y, groups, pos, range(8), m321)  # doctest: +SKIP
        0.7412
    """
    p = v.argmax(1)
    vals = []
    for s in seeds:
        rows = m321.sample_k(groups, s, 2)
        local = np.array([pos[int(rr)] for rr in rows])
        vals.append(float(balanced_accuracy_score(y[local], p[local])))
    return float(np.mean(vals))


def main() -> None:
    """Fit joint robust rule on 4 folds, evaluate on the 5th.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_562", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    bases = {"zsum": z, "stack": sk}
    report: dict[str, Any] = {"deployed": list(DEPLOYED), "folds": {}}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        groups = m321.k_groups(tr, ctx, 2)
        pos = {int(gg): i for i, gg in enumerate(tr)}
        best, best_w = -1.0, DEPLOYED
        for wf, wg, gamma in itertools.product(GRID, GRID, GAMMAS):
            worst = 1.0
            for B in bases.values():
                v = B[tr] + wf * fam[tr] + wg * glm[tr]
                v = v + runtime_bias(v, gamma)[None, :]
                worst = min(worst, k2_ba(v, y[tr], groups, pos, FIT_SEEDS, m321))
            if worst > best:
                best, best_w = worst, (wf, wg, gamma)
        te_groups = m321.k_groups(te, ctx, 2)
        te_pos = {int(gg): i for i, gg in enumerate(te)}
        held = {}
        for label, w in [("robust", best_w), ("deployed", DEPLOYED)]:
            vals = {}
            for name, B in bases.items():
                v = B[te] + w[0] * fam[te] + w[1] * glm[te]
                v = v + runtime_bias(v, w[2])[None, :]
                vals[name] = k2_ba(v, y[te], te_groups, te_pos, EVAL_SEEDS, m321)
            held[label] = vals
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
    p = OUT / "runtime_maximin_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
