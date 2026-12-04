#!/usr/bin/env python3
"""Pre-declared training-objective ablation for the famspec head.

The famspec head (C=0.05, balanced LR specialists) was fitted for within-family
argmax accuracy. This tests alternative C values (0.01/0.1/0.5) fitted fold-held
on the centered PB-115 features, gated with FAM+GLM and evaluated on fresh k=2
seeds. A better C would be a deployable head-only change.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/527_famspec_trainobj.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
CS = (0.01, 0.05, 0.1, 0.5)


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m307', '307_pb115_alt_heads_oof.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Fit famspec heads at alternative C, gate with FAM+GLM.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m307 = load_mod("m307_527", "307_pb115_alt_heads_oof.py")
    m257 = load_mod("m257_527", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    X = np.asarray(m307._load_pb115_module().load_features(), dtype=float)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, 100)
    Xc = X.copy()
    for g in groups:
        if len(g) >= 2:
            Xc[g] -= X[g].mean(0, keepdims=True)
    y, folds = ctx["y"], ctx["folds"]
    fams = m307._family_groups()
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    report: dict[str, Any] = {}
    for C in CS:
        proba = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            sc = StandardScaler().fit(Xc[tr])
            Xtr, Xte = sc.transform(Xc[tr]), sc.transform(Xc[te])
            for _fam, cols in fams.items():
                mask = np.isin(y[tr], cols)
                if len(cols) == 1:
                    proba[te, cols[0]] = 1.0 / len(fams)
                    continue
                local = np.array([cols.index(v) for v in y[tr][mask]])
                within = (LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=42)
                          .fit(Xtr[mask], local).predict_proba(Xte))
                proba[np.ix_(te, cols)] = within / len(fams)
        logp = np.log(np.clip(proba, 1e-10, 1))
        z = cg.normz(logp)
        g = cg.guarded_accept(z, f"famC{C}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"] = z, glm
        combo, _ = cg.gate_nm(trial, ctx)
        report[f"C{C}"] = {"guard": g, "combo": float(combo)}
        print(f"C={C} outer0={g['outer0']:.4f} corr={g['corr']:.4f} gate={g['gate']:.6f} "
              f"gain={g['gain']:+.6f} F3={g['F3']} FAMGLM={combo:.6f}", flush=True)
    p = OUT / "famspec_trainobj_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
