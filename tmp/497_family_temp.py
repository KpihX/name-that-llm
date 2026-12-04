#!/usr/bin/env python3
"""Pre-declared cross-fitted family-level temperature on the v47 mix.

Family-specific temperature scaling is a post-processing step that could be
deployed on the final submission logits with no new features. For each fold,
fit 6 family temperatures on the other 4 folds' k=2 BA and apply to the held
fold. Pre-declared temperature grid; full blocking guard on the transformed
signal; fresh-seed check.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/497_family_temp.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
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
GRID = (0.8, 0.9, 1.0, 1.1, 1.2)
FAMS = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
FAM_ID = np.array([next(i for i, f in enumerate(FAMS) if c.startswith(f)) for c in cg.CLASSES])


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


def main() -> None:
    """Fit/apply family temperatures cross-fitted, then gate.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_497", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {"fold_temps": {}}
    Zt = np.zeros_like(Z)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        groups = m321.k_groups(tr, ctx, 2)
        pos = {int(g): i for i, g in enumerate(tr)}

        def score(temps: np.ndarray, tr: np.ndarray = tr, groups: list[np.ndarray] = groups,
                  pos: dict[int, int] = pos) -> float:
            zz = Z[tr].copy()
            for fi in range(len(FAMS)):
                zz[:, FAM_ID == fi] *= temps[fi]
            p = zz.argmax(1)
            vals = []
            for s in range(16):
                rows = m321.sample_k(groups, s, 2)
                local = np.array([pos[int(r)] for r in rows])
                vals.append(balanced_accuracy_score(y[rows], p[local]))
            return float(np.mean(vals))

        best, bv = np.ones(len(FAMS)), score(np.ones(len(FAMS)))
        for fi in range(len(FAMS)):
            for t in GRID:
                cand = best.copy()
                cand[fi] = t
                s = score(cand)
                if s > bv:
                    bv, best = s, cand
        report["fold_temps"][f"f{f}"] = best.tolist()
        for fi in range(len(FAMS)):
            cols = np.where(FAM_ID == fi)[0]
            Zt[np.ix_(te, cols)] = Z[np.ix_(te, cols)] * best[fi]
    g = cg.guarded_accept(Zt, "famtemp", ctx, base)
    print("guard", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in g.items()}, flush=True)
    # fresh seeds
    groups = [g2 for f in range(5) for g2 in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
    for name, zz in [("v47", Z), ("famtemp", Zt)]:
        vals = [balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                        zz.argmax(1)[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]
        report.setdefault("fresh", {})[name] = float(np.mean(vals))
        print(name, f"fresh={np.mean(vals):.6f}", flush=True)
    p = OUT / "family_temp_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps({**report, "guard": g}, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
