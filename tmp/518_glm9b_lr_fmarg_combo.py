#!/usr/bin/env python3
"""Pre-declared FAM+GLM combos for the 518 GLM-9B family-marginal cells.

Uses the exact canonical cross-fitted ``gate_nm`` (weights fitted on 4 folds,
scored on the 5th, TS pinned 0.45). Mandatory controls: FAM+GLM (deployable
v47 pair, 0.768475) and FAM+GLM+G9 ridge (research best, 0.779252).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/518_glm9b_lr_fmarg_combo.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

REF_FAMGLM = 0.768475
REF_G9RIDGE = 0.779252
CS = (0.001, 0.01, 0.1)
ALPHAS = (0.5, 1.0)


def atomic(obj: dict[str, Any]) -> None:
    """Persist the combo report atomically.

    Args:
        obj: report dict.

    Returns:
        None.
    """
    path = OUT / "g9marg_lr_fmarg_combo_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load(path: Path) -> np.ndarray:
    """Load and z-score an OOF artifact.

    Args:
        path: OOF .npy path.

    Returns:
        z-scored (2699,18) matrix in CLASSES order.
    """
    a = np.asarray(np.load(path), dtype=float)
    if a.ndim == 3:
        a = a.mean(0)
    if a.shape != (2699, cg.K) or not np.isfinite(a).all():
        raise RuntimeError(f"bad OOF {path}: {a.shape}")
    return cg.normz(a)


def main() -> None:
    """Score controls and all six pre-declared combo cells.

    Returns:
        None.
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    fam = load(OUT / "famspec_center_k100_oof.npy")
    glm = load(OUT / "glm_marginal_0.50_oof.npy")
    g9r = load(OUT / "glm9b_p4_centered_group_oof.npy")
    report: dict[str, Any] = {"ref": cg.REF, "ref_fam_glm": REF_FAMGLM,
                              "ref_g9ridge_triple": REF_G9RIDGE, "cells": {}}

    def score(names: list[str], sig: dict[str, np.ndarray]) -> float:
        trial = dict(base["signals"])
        trial.update({k: sig[k] for k in names})
        g, _ = cg.gate_nm(trial, ctx)
        return float(g)

    for label, sig, names in (
        ("FAM+GLM", {"FAM": fam, "GLM": glm}, ["FAM", "GLM"]),
        ("FAM+GLM+G9ridge", {"FAM": fam, "GLM": glm, "G9": g9r}, ["FAM", "GLM", "G9"]),
    ):
        g = score(names, sig)
        report["cells"][label] = {"gate": g, "gain_vs_ref": g - cg.REF}
        print(f"{label:22s} gate={g:.9f} gain_vs_ref={g-cg.REF:+.6f}", flush=True)
        atomic(report)

    for c in CS:
        tag_c = str(c).replace(".", "p")
        for a in ALPHAS:
            tag_a = str(a).replace(".", "p")
            name = f"g9marg_C{tag_c}_a{tag_a}"
            path = OUT / f"{name}_oof.npy"
            if not path.exists():
                print(f"MISSING {path}", flush=True)
                continue
            cand = load(path)
            candz = cg.normz(cand)
            outer0 = float((cand[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
            corr = float(np.corrcoef(candz.ravel(), base["base_reference"].ravel())[0, 1])
            g = score(["FAM", "GLM", "CAND"], {"FAM": fam, "GLM": glm, "CAND": candz})
            report["cells"][name] = {
                "gate": g, "gain_vs_ref": g - cg.REF,
                "outer0": outer0, "corr": corr,
                "F1": bool(outer0 < 0.75), "F2": bool(corr < 0.88),
                "F3": bool(g - cg.REF > 0.005),
                "delta_vs_fam_glm": g - report["cells"]["FAM+GLM"]["gate"],
                "delta_vs_g9ridge": g - report["cells"]["FAM+GLM+G9ridge"]["gate"],
            }
            print(f"{name:22s} gate={g:.9f} gain={g-cg.REF:+.6f} F1={outer0:.4f} "
                  f"F2={corr:.4f} dFAMGLM={report['cells'][name]['delta_vs_fam_glm']:+.6f} "
                  f"dG9R={report['cells'][name]['delta_vs_g9ridge']:+.6f}", flush=True)
            atomic(report)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)
    print(f"DONE elapsed={report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
