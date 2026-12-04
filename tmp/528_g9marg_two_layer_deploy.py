#!/usr/bin/env python3
"""Pre-declared DEPLOYABLE 2-layer GLM-9B family-marginal head.

The kernel extracts GLM-9B layers 8+3 (comp_stack.py LM_HEADS), not all 9 layers.
exp516 tested a 2-layer centered ridge and failed (F3 +0.001, combo 0.763).
This applies the generalized family-marginal readout (18-way LR + 6-family
marginal log-odds) to those SAME 2 layers (8+3 = 8192-d) from halley features.
If guard-passing and additive to FAM+GLM, it is deployable via a compact head.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/528_g9marg_two_layer_deploy.py  # doctest: +SKIP
"""

from __future__ import annotations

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
D = ROOT / "assets" / "inputs" / "halley_rebuild" / "halley_glm9b_p4"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
CS = (0.001, 0.01, 0.1)
ALPHAS = (0.5, 1.0)
FAMS = (("claude", 5), ("gemini", 4), ("glm", 2), ("gpt", 5), ("kimi", 1), ("qwen", 1))
FID = np.concatenate([np.full(n, i) for i, (_f, n) in enumerate(FAMS)])


def main() -> None:
    """Fit 2-layer family-marginal heads and gate.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    N = ctx["N"]
    X = np.zeros((N, 8192), dtype=np.float32)
    files = [("val_feats.npy", "val_idx.npy")] + [(f"fold{k}_val_feats.npy", f"fold{k}_val_idx.npy") for k in range(1, 5)]
    for ff, fi in files:
        feats = np.load(D / ff)
        idx = np.load(D / fi).astype(int)
        L = feats.reshape(len(feats), 9, 4096)
        X[idx] = np.concatenate([L[:, 8, :], L[:, 3, :]], axis=1)
    assert np.isfinite(X).all()
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for C in CS:
        proba = np.zeros((N, cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=0)
            model.fit(Xtr, y[tr])
            proba[te] = np.clip(model.predict_proba(Xte), 1e-10, 1.0)
        for alpha in ALPHAS:
            logp = np.log(proba)
            marg = np.zeros_like(logp)
            for i in range(6):
                cols = np.where(FID == i)[0]
                m = logp[:, cols].max(1, keepdims=True)
                lm = m + np.log(np.exp(logp[:, cols] - m).sum(1, keepdims=True)) - np.log(len(cols))
                marg[:, cols] = lm
            ll = logp + alpha * (marg - np.log(1 / 6))
            ll -= ll.mean(1, keepdims=True)
            z = cg.normz(ll)
            g = cg.guarded_accept(ll, f"g9m2_C{C}_a{alpha}", ctx, base)
            trial = dict(base["signals"])
            trial["FAM"], trial["GLM"], trial["G9M"] = fam, glm, z
            combo, _ = cg.gate_nm(trial, ctx)
            key = f"C{C}_a{alpha}"
            report[key] = {"guard": g, "combo": float(combo)}
            print(f"{key}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} gate={g['gate']:.6f} "
                  f"gain={g['gain']:+.6f} F3={g['F3']} combo={combo:.6f}", flush=True)
    p = OUT / "g9marg_two_layer_deploy_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
