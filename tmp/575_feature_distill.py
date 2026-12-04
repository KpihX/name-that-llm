#!/usr/bin/env python3
"""Feature-level distillation of the permutation-corrected centered7 ENS.

Hypothesis: logit/text Ridge, MLP and text-only distillation of the corrected
centered7 ENS all failed F3. Test a FEATURE-level readout instead.

Inventory finding (step 1): the exact train-OOF hidden-state features for the
five v49 kernel readers (q14v5/q8v5/ll8v5/n14b_clean/q25_14, cell 28) are NOT
cached locally and their adapters/base models (Qwen3-14B, Qwen2.5-14B) are
absent, so no honest cross-fitted readout over those exact features is possible
without forbidden multi-GB downloads. The closest DEPLOYABLE clean representation
that the kernel does compute at runtime is the leak-free L24 reader log-probs
(q14v5/q8v5/ll8v5 honest OOF from kaushik). This script cross-fits Ridge and a
small MLP from those reader outputs (and a superset with the base signals) to
the corrected ENS, gates every result with the canonical F1/F2/F3 guard, and
compares the deployed FAM+GLM+DIST combo to the 0.768475 control. No heavy
compute (tiny 2699xN matrices, local CPU only with bounded threads), no GPU,
no Kaggle action. Pre-declared grids, atomic artifacts.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/575_feature_distill.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
ALPHAS = (1.0, 10.0, 100.0)
HIDDEN = (32, 64)
CONTROL = 0.768475
WEIGHTS = (0.05, 0.10, 0.20)


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def crossfit(est: Any, X: np.ndarray, ymat: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions from a cloneable estimator, prompt-grouped folds."""
    import copy

    pred = np.zeros_like(ymat)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        mdl = copy.deepcopy(est)
        mdl.fit(X[tr], ymat[tr])
        pred[te] = mdl.predict(X[te])
    return pred


def main() -> None:
    ctx = cg.context()
    b = cg.baseline(ctx)
    folds = ctx["folds"]
    ens = cg.normz(np.load(OUT / "centered7_ensemble_cls_oof.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))

    # Deployable feature blocks (all computed at Kaggle runtime / clean OOF).
    l24 = [
        cg.normz(np.load(OUT / f"{n}_honest_oof.npy"))
        for n in ("q14v5", "q8v5", "ll8v5")
    ]
    X_l24 = np.concatenate(l24, axis=1)
    base = [b["signals"][k] for k in sorted(b["signals"])]
    X_all = np.concatenate([X_l24] + base + [fam, glm], axis=1)

    report: dict[str, Any] = {
        "task": "feature-level distillation of corrected centered7 ENS (research only)",
        "window": "open ~60h, DSI 2026-12-07 07:45 boundary (verified via check_window.py)",
        "inventory": {
            "exact_5_reader_hidden_features_available": False,
            "reason": "cell 28 readers q14v5/q8v5/ll8v5/n14b_clean/q25_14 have no cached "
                      "train-OOF hidden-state features; adapters/bases absent; only "
                      "leak-free log-probs for q14v5/q8v5/ll8v5 (kaushik honest dump).",
            "deployable_feature_sets": {"l24": X_l24.shape, "all": X_all.shape},
        },
        "control_base_FAM_GLM": CONTROL,
        "reference": cg.REF,
        "candidates": {},
    }
    best: dict[str, Any] = {"gate": float("-inf")}

    def evaluate(tag: str, X: np.ndarray, pred: np.ndarray) -> None:
        nonlocal best
        corr = float(np.corrcoef(pred.ravel(), ens.ravel())[0, 1])
        sig = cg.normz(pred)
        atomic_npy(OUT / f"575_{tag}_signal.npy", sig)
        g = cg.guarded_accept(sig, tag, ctx, b)
        t = dict(b["signals"])
        t["FAM"], t["GLM"], t["DIST"] = fam, glm, sig
        gate, _ = cg.gate_nm(t, ctx)
        rec = {
            "feature_set": "l24" if X is X_l24 else "all",
            "ens_corr": round(corr, 6),
            "outer0": round(g["outer0"], 6),
            "F1": bool(g["F1"]),
            "corr_to_gate": round(g["corr"], 6),
            "F2": bool(g["F2"]),
            "F3_gain": round(g["gain"], 6),
            "F3": bool(g["F3"]),
            "all_guards_pass": bool(g["all_guards_pass"]),
            "combo_FAM_GLM_DIST_gate": round(float(gate), 6),
            "beats_control": bool(gate > CONTROL),
        }
        report["candidates"][tag] = rec
        if gate > best["gate"]:
            best = {"tag": tag, "gate": float(gate), "rec": rec}
        print(f"{tag:24s} corr={corr:.4f} outer0={g['outer0']:.4f} "
              f"F2corr={g['corr']:.4f} F3={g['gain']:+.5f} "
              f"combo={gate:.6f} guards={g['all_guards_pass']}", flush=True)

    for alpha in ALPHAS:
        pred = crossfit(Ridge(alpha=alpha), X_l24, ens, folds)
        evaluate(f"ridge_l24_a{alpha:g}", X_l24, pred)
    for h in HIDDEN:
        pred = crossfit(
            MLPRegressor(hidden_layer_sizes=(h,), max_iter=400, random_state=42,
                         early_stopping=False, learning_rate_init=0.01),
            X_l24, ens, folds,
        )
        evaluate(f"mlp_l24_h{h}", X_l24, pred)
    pred = crossfit(Ridge(alpha=10.0), X_all, ens, folds)
    evaluate("ridge_all_a10", X_all, pred)

    # Cheap, non-deployable diagnostic: ENS is a deterministic blend of halley
    # readers whose hidden features exist locally but are HF-only at runtime.
    diag: dict[str, Any] = {}
    perm = [cg.HALLEY.index(c) for c in cg.CLASSES]
    for n in ("lora14b_e2", "lora14b_p9", "lora14b_p10", "pub_q14v5", "pub_q8v5", "pub_ll8v5"):
        p = ROOT / "assets/inputs/halley_oof" / f"{n}.npy"
        if p.exists():
            a = np.asarray(np.load(p), dtype=float)
            if a.shape == (ctx["N"], cg.K):
                diag[n] = round(
                    float(np.corrcoef(cg.normz(a[:, perm]).ravel(), ens.ravel())[0, 1]), 6
                )
    report["non_deployable_diagnostic_ens_component_corr"] = diag

    report["best"] = best
    report["verdict"] = (
        "Family blocked at inventory: exact 5-reader hidden-state features unavailable. "
        "Closest deployable feature distillation (honest L24 reader outputs) evaluated; "
        "see per-candidate F1/F2/F3 and combo gate vs 0.768475 control. "
        "No notebook/push/submit; no new Kaggle dataset."
    )
    atomic_json(OUT / "575_feature_distill_meta.json", report)
    print("best", best["tag"], round(best["gate"], 6), flush=True)


if __name__ == "__main__":
    main()
