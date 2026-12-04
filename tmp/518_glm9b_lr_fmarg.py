#!/usr/bin/env python3
"""Fold-held generalized family-marginal readout on the frozen GLM-9B features.

Novel hypothesis, structurally different from the centered-ridge / plain /
prototype heads already tried on the halley GLM-4-9B 36864-d features (9 layers
x 4096): fit a fold-held 18-way LogisticRegression head, then apply the v46
generalized family-marginal mechanism -- for each of the six families
(claude/gemini/glm/gpt/kimi/qwen), add ``alpha*log(p_family/(1/6))`` to the
logits of that family's classes, where ``p_family`` is the summed softmax mass
inside the family block. All settings are pre-declared: C in {0.001,0.01,0.1},
alpha in {0.5,1.0}. No tuning, no test data, light local CPU only.

The features are fold-held by the halley adapters (each fragment covers 30
distinct prompts, no prompt shared between fragments). The LR fit/predict split
uses the canonical utkarsh prompt-disjoint folds, so neither the LR nor the
adapter saw a held row's prompt label.

Outputs: one finite (2699,18) log-prob OOF per (C, alpha) cell at
``assets/outputs/g9marg_C<c>_a<a>_oof.npy`` plus an atomic JSON report.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/518_glm9b_lr_fmarg.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax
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
FAMS = {
    "claude": ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"),
    "gemini": ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "glm": ("glm-5.3", "glm-5.3-flash"),
    "gpt": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
    "kimi": ("kimi-k3",),
    "qwen": ("qwen3.8-max",),
}


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a JSON report atomically.

    Args:
        path: destination path.
        obj: JSON-serialisable report.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    """Write a numpy array atomically.

    Args:
        path: destination path.
        arr: array to save.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)


def assemble_features(ctx: dict[str, Any]) -> np.ndarray:
    """Assemble the frozen 36864-d GLM-9B features into train-row order.

    Args:
        ctx: canonical gate context (labels, folds, row count).

    Returns:
        (N, 36864) float32 matrix, one finite row per official train row.
    """
    x = np.zeros((ctx["N"], 9 * 4096), dtype=np.float32)
    seen = np.zeros(ctx["N"], dtype=int)
    for k in range(5):
        stem = "val" if k == 0 else f"fold{k}_val"
        f = np.asarray(np.load(D / f"{stem}_feats.npy"), dtype=np.float32)
        idx = np.asarray(np.load(D / f"{stem}_idx.npy"), dtype=int)
        if f.shape != (len(idx), 9 * 4096) or not np.isfinite(f).all():
            raise RuntimeError(f"{stem}: bad shape/finiteness {f.shape}")
        if (idx < 0).any() or (idx >= ctx["N"]).any():
            raise RuntimeError(f"{stem}: out-of-range row indices")
        x[idx] = f
        seen[idx] += 1
    if not (seen == 1).all() or not np.isfinite(x).all():
        raise RuntimeError("feature assembly: coverage or finiteness failure")
    return x


def family_logprior(ll: np.ndarray, alpha: float) -> np.ndarray:
    """Apply the six-family marginal log-prior and return final log-probs.

    Args:
        ll: (N,18) log-probs from the 18-way head, CLASSES column order.
        alpha: pre-declared strength of the family log-odds update.

    Returns:
        (N,18) finite log-probs after adding alpha*log(p_fam/(1/6)).
    """
    p = np.exp(ll)
    adjusted = ll.copy()
    for members in FAMS.values():
        cols = [cg.CLASSES.index(c) for c in members]
        p_fam = np.clip(p[:, cols].sum(1), 1e-12, 1.0)
        adjusted[:, cols] += alpha * np.log(p_fam / (1.0 / 6.0))[:, None]
    return log_softmax(adjusted, axis=1)


def main() -> None:
    """Fit all pre-declared cells, save OOFs and persist an audit report.

    Returns:
        None.
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    x = assemble_features(ctx)
    y, folds = ctx["y"], ctx["folds"]
    print(f"features {x.shape} finite={np.isfinite(x).all()} elapsed={time.time()-t0:.1f}s", flush=True)
    report: dict[str, Any] = {
        "ref": cg.REF,
        "features": {"shape": list(x.shape), "dtype": str(x.dtype),
                     "fragment_prompts": 30, "fold_split": "canonical utkarsh folds.npy"},
        "grid": {"C": list(CS), "alpha": list(ALPHAS)},
        "cells": {},
    }
    for c in CS:
        tag_c = str(c).replace(".", "p")
        ll_path = OUT / f"g9marg_base_C{tag_c}_ll.npy"
        if ll_path.exists():
            ll = np.asarray(np.load(ll_path), dtype=float)
            if ll.shape != (ctx["N"], cg.K) or not np.isfinite(ll).all():
                raise RuntimeError(f"{ll_path}: bad cached base log-probs")
            print(f"C={c} REUSED cached base log-probs from {ll_path}", flush=True)
        else:
            ll = np.zeros((ctx["N"], cg.K), dtype=float)
            fit_s = time.time()
            for f in range(5):
                tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
                sc = StandardScaler().fit(x[tr])
                lr = LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
                lr.fit(sc.transform(x[tr]), y[tr])
                ll[te] = log_softmax(lr.decision_function(sc.transform(x[te])), axis=1)
                print(f"C={c} fold{f} fit done ({time.time()-fit_s:.1f}s)", flush=True)
            atomic_npy(ll_path, ll)
        base_ba = float((ll.argmax(1) == y).mean())
        base_o0 = float((ll[ctx["m0"]].argmax(1) == y[ctx["m0"]]).mean())
        report["cells"][f"base_C{tag_c}"] = {"full_argmax_ba": base_ba, "outer0_argmax": base_o0}
        print(f"C={c} base BA={base_ba:.6f} outer0={base_o0:.6f}", flush=True)
        for a in ALPHAS:
            tag_a = str(a).replace(".", "p")
            name = f"g9marg_C{tag_c}_a{tag_a}"
            oof = family_logprior(ll, a)
            if oof.shape != (ctx["N"], cg.K) or not np.isfinite(oof).all():
                raise RuntimeError(f"{name}: bad shape/finiteness")
            atomic_npy(OUT / f"{name}_oof.npy", oof)
            ba = float((oof.argmax(1) == y).mean())
            o0 = float((oof[ctx["m0"]].argmax(1) == y[ctx["m0"]]).mean())
            corr = float(np.corrcoef(cg.normz(oof).ravel(), base["base_reference"].ravel())[0, 1])
            report["cells"][name] = {"full_argmax_ba": ba, "outer0_argmax": o0, "corr": corr,
                                     "source": str(OUT / f"{name}_oof.npy")}
            atomic_json(OUT / "g9marg_lr_fmarg_meta.json", report)
            print(f"{name} BA={ba:.6f} outer0={o0:.6f} corr={corr:.6f}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(OUT / "g9marg_lr_fmarg_meta.json", report)
    print(f"DONE elapsed={report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
