#!/usr/bin/env python3
"""Pre-declared deployable GLM-9B head using ONLY the kernel's 2 extracted layers.

The research G9 signal (glm9b_p4_centered_group, gate +0.0108 over FAM+GLM)
uses 9 layers x 4096 = 36864 halley features. The v47 kernel extracts only
GLM-4-9B layers 8 and 3 (comp_stack.py LM_HEADS `('glm9b','glm4',4096,
[(8,'mean'),(3,'mean')])`). This fits a fold-held centered ridge head on
ONLY layers 8+3 from halley val_feats to test whether the research gain
survives with the kernel-deployable feature layout.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/516_glm9b_two_layer_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
D = ROOT / "assets" / "inputs" / "halley_rebuild" / "halley_glm9b_p4"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
LAMBDAS = (1.0, 100.0)


def load(feat_file: str, idx_file: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a fold's features and row indices.

    Args:
        feat_file: feature .npy name.
        idx_file: index .npy name.

    Returns:
        (features float64, row indices int).

    Examples::

        >>> X, idx = load('val_feats.npy', 'val_idx.npy')  # doctest: +SKIP
    """
    X = np.asarray(np.load(D / feat_file), dtype=np.float64)
    idx = np.asarray(np.load(D / idx_file), dtype=int)
    return X, idx


def main() -> None:
    """Fit 2-layer GLM-9B heads and gate them.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    folds = [("val_feats.npy", "val_idx.npy")] + [
        (f"fold{k}_val_feats.npy", f"fold{k}_val_idx.npy") for k in range(1, 5)
    ]
    Xall = np.zeros((ctx["N"], 8192), dtype=np.float64)
    for ff, fi in folds:
        X, idx = load(ff, fi)
        # 9 layers x 4096 -> take layers 8 and 3 means.
        L = X.reshape(len(X), 9, 4096)
        Xall[idx] = np.concatenate([L[:, 8, :], L[:, 3, :]], axis=1)
    assert np.isfinite(Xall).all()
    report: dict[str, Any] = {}
    for lam in LAMBDAS:
        logp = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(ctx["folds"] != f)[0]
            te = np.where(ctx["folds"] == f)[0]
            # label-free group centering: subtract mean over train rows
            Xc = Xall.copy()
            Xc[tr] -= Xall[tr].mean(0, keepdims=True)
            Xc[te] -= Xall[tr].mean(0, keepdims=True)
            M = Xc[tr].T @ Xc[tr] + lam * np.eye(Xc.shape[1])
            W = np.linalg.solve(M, Xc[tr].T @ np.eye(cg.K)[ctx["y"][tr]])
            z = Xc[te] @ W
            z -= z.max(1, keepdims=True)
            logp[te] = z - np.log(np.exp(z).sum(1, keepdims=True))
        g = cg.guarded_accept(logp, f"g9b2l{lam}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["G9B"] = fam, glm, cg.normz(logp)
        combo, _ = cg.gate_nm(trial, ctx)
        report[f"l{lam}"] = {"guard": g, "combo": float(combo)}
        print(f"lam={lam} outer0={g['outer0']:.4f} corr={g['corr']:.4f} "
              f"gate={g['gate']:.6f} gain={g['gain']:+.6f} F3={g['F3']} "
              f"FAMGLM+G9B={combo:.6f}", flush=True)
    p = OUT / "glm9b_two_layer_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
