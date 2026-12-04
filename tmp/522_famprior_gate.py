#!/usr/bin/env python3
"""Apply the SVD novel-pool family posterior as a log-space prior on v47.

Consumes the two OOF family log-posteriors produced on an xssh host by
``tmp/521_famprior_fit_remote.py`` and applies the PRE-DECLARED adjustment

    Z_adj[:, cols_f] = Z_v47[:, cols_f] + w * log(p_f / (1/6)),  w in {0.1,0.25,0.5}

to only the 6 family blocks of the deployed v47 18-way mix
(``Z_v47 = zbase + 0.02671*normz(famspec) + 0.07963*normz(glm)``).
No post-result tuning. Runs the F1/F2/F3 guard on every cell and the exact
tmp/499 fresh k=1/2/3 seed protocol (64 seeds, 8000-8063) for an
apples-to-apples comparison against the frozen v47 k=2 BA 0.7476654366.

Nothing is promoted and no Kaggle action is taken.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/522_famprior_gate.py  # doctest: +SKIP
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
GRID = (0.1, 0.25, 0.5)
V47_K2 = 0.7476654365999017  # frozen tmp/499 value, reported for reference
P_REF = 1.0 / 6.0
FAM_NAMES = ["claude", "gemini", "glm", "gpt", "kimi", "qwen"]


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module by path."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fam_blocks() -> list[np.ndarray]:
    """Column indices of each of the 6 family blocks in canonical CLASSES order."""
    return [np.array([i for i, c in enumerate(cg.CLASSES)
                      if c.startswith(f)], dtype=int) for f in FAM_NAMES]


def v47_logits(ctx: dict[str, Any], base: dict[str, Any]) -> np.ndarray:
    """Exact deployed v47 18-way OOF mix (no new weights)."""
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    return zbase + 0.02671 * fam + 0.07963 * glm


def fam_gt(ctx: dict[str, Any]) -> np.ndarray:
    """Official rows' 6-way family ids from the public taxonomy."""
    return np.array([FAM_NAMES.index(next(f for f in FAM_NAMES if c.startswith(f)))
                     for c in cg.CLASSES], dtype=int)[ctx["y"]]


def atomic_json(name: str, obj: dict[str, Any]) -> Path:
    """Atomically persist a JSON report under assets/outputs."""
    path = OUT / name
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def atomic_npy(name: str, arr: np.ndarray) -> Path:
    """Atomically persist a finite (2699,18) logit matrix."""
    if arr.shape != (2699, 18) or not np.isfinite(arr).all():
        raise ValueError(f"bad candidate logits {arr.shape}")
    path = OUT / name
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.asarray(arr, dtype=np.float64))
    os.replace(tmp, path)
    return path


def main() -> None:
    """Build the grid, gate all cells, score fresh k=1/2/3, persist the report."""
    m321 = load_mod("m321_522", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift {base['baseline_nm']}")
    Z = v47_logits(ctx, base)
    blocks = fam_blocks()
    if [len(b) for b in blocks] != [5, 4, 2, 5, 1, 1]:
        raise ValueError(f"unexpected family blocks {[len(b) for b in blocks]}")

    y = ctx["y"]
    groups = {k: [g for f in range(5) for g in
                  m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
              for k in (1, 2, 3)}

    def fresh(pred: np.ndarray, k: int) -> float:
        vals = [balanced_accuracy_score(y[m321.sample_k(groups[k], s, k)],
                                        pred[m321.sample_k(groups[k], s, k)])
                for s in range(8000, 8064)]
        return float(np.mean(vals))

    # Reference: the untouched v47 mix, recomputed in this process.
    ref_fresh = {f"k{k}": fresh(Z.argmax(1), k) for k in (1, 2, 3)}
    print(f"v47 reference fresh k2={ref_fresh['k2']:.6f} (frozen {V47_K2:.6f})", flush=True)

    report: dict[str, Any] = {
        "experiment": 522,
        "hypothesis": "SVD(256) novel-pool family posterior as a log-space prior "
        "(w*log(p_f/1/6)) on the deployed v47 18-way mix",
        "ref": cg.REF,
        "ref_reproduced": base["baseline_nm"],
        "v47_frozen_k2": V47_K2,
        "v47_recomputed_fresh": ref_fresh,
        "w_grid": list(GRID),
        "p_ref": P_REF,
        "cells": {},
    }

    for arm, qname in (("novel", "521_q_novel_svd.npy"),
                       ("agree", "521_q_agree_svd.npy")):
        q = np.load(OUT / qname)  # (2699,6) log posterior, FAM_NAMES order
        if q.shape != (ctx["N"], 6) or not np.isfinite(q).all():
            raise ValueError(f"bad family posterior {qname} {q.shape}")
        p = np.exp(q)
        logprior = np.log(np.clip(p, 1e-12, 1.0) / P_REF)
        report[f"{arm}_family"] = {
            "log_posterior": qname,
            "acc_oof": float(accuracy_score(fam_gt(ctx), q.argmax(1))),
            "acc_outer0": float(accuracy_score(fam_gt(ctx)[ctx["m0"]],
                                               q.argmax(1)[ctx["m0"]])),
            "ba_oof": float(balanced_accuracy_score(fam_gt(ctx), q.argmax(1))),
        }
        for w in GRID:
            Zadj = Z.copy()
            for f, cols in enumerate(blocks):
                Zadj[:, cols] += w * logprior[:, f:f + 1]
            tag = f"famprior_{arm}_w{w:g}".replace(".", "p")
            pth = atomic_npy(f"{tag}.npy", Zadj)
            g = cg.guarded_accept(Zadj, tag, ctx, base)
            cell = {
                "guard": g,
                "fresh": {f"k{k}": fresh(Zadj.argmax(1), k) for k in (1, 2, 3)},
                "artifact": str(pth.relative_to(ROOT)),
            }
            cell["fresh"]["gain_vs_v47_k2"] = cell["fresh"]["k2"] - ref_fresh["k2"]
            cell["stable_gain_k2"] = bool(cell["fresh"]["gain_vs_v47_k2"] > 0.005)
            report["cells"][tag] = cell
            print(f"{tag:26s} F1={g['outer0']:.6f}({g['F1']}) F2={g['corr']:.6f}({g['F2']}) "
                  f"F3={g['gain']:+.6f}({g['F3']}) gate={g['gate']:.6f} "
                  f"all={g['all_guards_pass']} fresh_k2={cell['fresh']['k2']:.6f} "
                  f"gain={cell['fresh']['gain_vs_v47_k2']:+.6f}", flush=True)

    # The canonical gate command is run verbatim on this primary artifact.
    atomic_npy("famprior_oof.npy", np.load(OUT / "famprior_novel_w0p25.npy"))
    report["primary"] = "famprior_oof.npy = famprior_novel_w0p25.npy"
    report["passing_guards"] = [k for k, v in report["cells"].items()
                                if v["guard"]["all_guards_pass"]]
    report["stable_fresh_gains"] = [k for k, v in report["cells"].items()
                                    if v["stable_gain_k2"]]
    dest = atomic_json("522_famprior_gate_meta.json", report)
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main()
