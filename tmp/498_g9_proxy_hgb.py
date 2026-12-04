#!/usr/bin/env python3
"""Pre-declared non-linear G9 proxy from deployed PB-115 features.

tmp/496 showed a fold-held RIDGE from centered PB-115 to G9's 18-way z-scores
correlates only 0.28 and lowers the FAM+GLM gate. This tests a non-linear head
(HistGradientBoosting) on the same fold-held setup, plus a class-wise ensemble
of ridge+HGB. If corr_to_G9 rises materially and the gate improves, the proxy is
deployable inside v47's notebook with no new model.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/498_g9_proxy_hgb.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
LEAVES = (7, 15)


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
    """Fit non-linear G9 proxies and gate them with FAM+GLM.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m307 = load_mod("m307_498", "307_pb115_alt_heads_oof.py")
    m257 = load_mod("m257_498", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    X = np.asarray(m307._load_pb115_module().load_features(), dtype=float)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, 100)
    Xc = X.copy()
    for g in groups:
        if len(g) >= 2:
            Xc[g] -= Xc[g].mean(0, keepdims=True)
    G9 = cg.normz(np.load(OUT / "glm9b_p4_centered_group_oof.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    trial0 = dict(base["signals"])
    trial0["FAM"], trial0["GLM"] = fam, glm
    g0, _ = cg.gate_nm(trial0, ctx)
    print(f"FAM+GLM base gate={g0:.6f}", flush=True)
    report: dict[str, Any] = {"base_gate": float(g0), "cells": {}}
    for leaves in LEAVES:
        pred = np.zeros_like(G9)
        for f in range(5):
            tr = np.where(ctx["folds"] != f)[0]
            te = np.where(ctx["folds"] == f)[0]
            # Fit one regressor per class to keep runtime bounded.
            for c in range(cg.K):
                model = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=leaves,
                                                       learning_rate=0.06, random_state=0)
                model.fit(Xc[tr], G9[tr, c])
                pred[te, c] = model.predict(Xc[te])
        corr_g9 = float(np.corrcoef(pred.ravel(), G9.ravel())[0, 1])
        trial = dict(trial0)
        trial["G9H"] = cg.normz(pred)
        gate, _ = cg.gate_nm(trial, ctx)
        g = cg.guarded_accept(pred, f"g9h{leaves}", ctx, base)
        report["cells"][f"l{leaves}"] = {"corr_to_g9": corr_g9, "gate": float(gate),
                                          "delta": float(gate - g0), "guard": g}
        print(f"hgb leaves={leaves} corrG9={corr_g9:.4f} gate={gate:.6f} delta={gate - g0:+.6f} "
              f"F3={g['F3']}", flush=True)
    p = OUT / "g9_proxy_hgb_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
