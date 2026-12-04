#!/usr/bin/env python3
"""Cross-fit the public 0.730 notebooks' GLM-vs-non-GLM marginal log-odds delta.

Verbatim mechanism extracted with Python over the notebook JSON (cell 33 of
``tmp/pubnb_goodpjw_ablate/name-that-llm-paired-lb-ablations-lb-0-730.ipynb``):

* ``marginal_logodds(ll_18, labels)`` — 3-way GLM log-odds update; only the two
  GLM columns (``glm-5.3``, ``glm-5.3-flash``) are non-zero, the other 16 classes
  are left unperturbed.
* ``compute_hybrid_delta(zl, ll_18, labels, W, h_ref, ...)`` — entropy-matched
  blend of the 18-class PB115 likelihood and that marginal term.

Pre-declared constants (published, never tuned): W=1.5,
entropy_ref=0.5692304418233374, marg_w=1.2, marg_href=0.90, and
hybrid_alpha in {0.0, 0.30, 0.50, 0.60}.

Cross-fit / leakage statement: the only fitted estimator in the chain is the
PB115 head of ``tmp/249_pb115_oof.py``, already refit strictly inside each
prompt-disjoint utkarsh fold. ``zl`` is ``log_softmax`` of the frozen
``BASE_REFERENCE_WEIGHTS`` stack (no fitted parameter). Both
``marginal_logodds`` and ``compute_hybrid_delta`` are deterministic functions
of logits only — no labels, no fold-local target statistics and no outer0
tuning. Temperature matching uses only the held-out fold's unlabeled logits,
so no label leakage occurs at any step.

Writes atomically: ``assets/outputs/glm_marginal_<alpha>_oof.npy`` (2699x18,
CLASSES order) plus ``assets/outputs/glm_marginal_oof_meta.json``.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/311_glm_marginal_oof.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
ALPHAS = (0.0, 0.30, 0.50, 0.60)

# Published constants (cell 33 + cell 35 of the pulled 0.730 notebook).
W = 1.5
ENTROPY_REF = 0.5692304418233374
MARG_W = 1.2
MARG_HREF = 0.90


# ---- verbatim from notebook cell 33 (prefix_variant_stage.py) ----------------


def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    """T' with mean entropy of log_softmax(T' z) equal to h_ref (entropy decreases with T')."""
    lo, hi = 1e-3, 1e3
    if entropy(log_softmax(z * hi, 1)) > h_ref or entropy(log_softmax(z * lo, 1)) < h_ref:
        raise ValueError("entropy_ref out of reach")
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def marginal_logodds(ll_18, labels):
    """Compute 3-way GLM vs non-GLM log-odds update (zero perturbation among the 16 non-GLM classes)."""
    g53 = labels.index("glm-5.3")
    gf = labels.index("glm-5.3-flash")
    non_glm = np.ones(len(labels), dtype=bool)
    non_glm[[g53, gf]] = False
    p18 = np.clip(np.exp(ll_18), 1e-8, 1.0)
    p_other = np.clip(p18[:, non_glm].sum(1), 1e-8, 1.0)
    non_prior = np.log(1.0 / float(non_glm.sum()))
    out = np.zeros_like(ll_18)
    out[:, g53] = np.log(p18[:, g53]) - (np.log(p_other) + non_prior)
    out[:, gf] = np.log(p18[:, gf]) - (np.log(p_other) + non_prior)
    return out


def compute_hybrid_delta(
    zl, ll_18, labels, W, h_ref, hybrid_alpha=0.20, marg_w=1.2, marg_href=0.90, ll_m3_override=None
):
    """Combine calibrated 18-class GLM logp with zero-non-GLM-noise marginal GLM log-odds."""
    tp18 = match_temperature(zl, h_ref)
    w18 = W / tp18
    if hybrid_alpha <= 0.0:
        return w18 * ll_18, {"tp18": tp18, "w18": w18, "tp3": None, "w3": 0.0, "hybrid_alpha": 0.0}
    tp3 = match_temperature(zl, marg_href)
    w3 = marg_w / tp3
    ll_m3 = ll_m3_override if ll_m3_override is not None else marginal_logodds(ll_18, labels)
    delta = (1.0 - hybrid_alpha) * w18 * ll_18 + hybrid_alpha * w3 * ll_m3
    return delta, {"tp18": tp18, "w18": w18, "tp3": tp3, "w3": w3, "hybrid_alpha": hybrid_alpha}


# ---- cross-fit assembly -----------------------------------------------------


def atomic_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)


def build(ctx: dict) -> tuple[dict[float, np.ndarray], dict]:
    """Return one (2699,18) delta matrix per pre-declared alpha, plus diagnostics."""
    labels = cg.CLASSES
    ll = np.asarray(np.load(OUT / "pb115_oof_logits.npy"), dtype=float)
    if ll.shape != (ctx["N"], cg.K) or not np.isfinite(ll).all():
        raise ValueError("PB115 OOF matrix misaligned or non-finite")
    z = cg.base_z(ctx)
    mixed = sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    zl = log_softmax(mixed, axis=1)
    folds = ctx["folds"]
    y = ctx["y"]

    out: dict[float, np.ndarray] = {}
    diag: dict[str, dict] = {}
    marg = marginal_logodds(ll, labels)
    nz = np.flatnonzero(np.abs(marg).sum(0) > 0)
    expected = sorted([labels.index("glm-5.3"), labels.index("glm-5.3-flash")])
    assert nz.tolist() == expected, f"marginal term touched unexpected classes: {nz}"

    for alpha in ALPHAS:
        delta = np.zeros_like(ll)
        per_fold = {}
        for f in range(5):
            te = np.where(folds == f)[0]
            # Strict fold-local assembly; temperature matching sees only the
            # held-out fold's unlabeled logits (no labels anywhere in this rule).
            d, info = compute_hybrid_delta(
                zl[te],
                ll[te],
                labels,
                W,
                ENTROPY_REF,
                hybrid_alpha=alpha,
                marg_w=MARG_W,
                marg_href=MARG_HREF,
            )
            delta[te] = d
            per_fold[str(f)] = {k: (float(v) if v is not None else None) for k, v in info.items()}
        if not np.isfinite(delta).all():
            raise ValueError(f"non-finite delta at alpha={alpha}")
        out[alpha] = delta
        diag[f"{alpha:.2f}"] = {
            "alpha": alpha,
            "per_fold_temperatures": per_fold,
            "entropy_zl": entropy(zl),
            "argmax_ba_full": float((delta.argmax(1) == y).mean()),
            "argmax_ba_outer0": float((delta[ctx["m0"]].argmax(1) == y[ctx["m0"]]).mean()),
            "changed_vs_pb115_argmax": int((delta.argmax(1) != ll.argmax(1)).sum()),
        }
    return out, diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", type=Path, default=OUT / "glm_marginal_oof_meta.json")
    args = ap.parse_args(argv)
    ctx = cg.context()
    matrices, diag = build(ctx)
    paths = {}
    for alpha, arr in matrices.items():
        name = f"glm_marginal_{alpha:.2f}_oof.npy"
        p = OUT / name
        old = np.load(p) if p.exists() else None
        if old is None or not np.array_equal(old, arr):
            atomic_save(p, arr)
        paths[f"{alpha:.2f}"] = str(p)
        print(
            f"{name}: shape={arr.shape} outer0={diag[f'{alpha:.2f}']['argmax_ba_outer0']:.6f}",
            flush=True,
        )
    meta = {
        "signal": "glm_marginal_delta",
        "source_notebook": "tmp/pubnb_goodpjw_ablate/name-that-llm-paired-lb-ablations-lb-0-730.ipynb",
        "source_cells": [33, 35],
        "functions": ["entropy", "match_temperature", "marginal_logodds", "compute_hybrid_delta"],
        "constants": {
            "W": W,
            "entropy_ref": ENTROPY_REF,
            "marg_w": MARG_W,
            "marg_href": MARG_HREF,
            "alphas": list(ALPHAS),
        },
        "inputs": {
            "ll_18": "assets/outputs/pb115_oof_logits.npy (prompt-grouped OOF, exp249)",
            "zl": "log_softmax of frozen BASE_REFERENCE_WEIGHTS over canonical base_z (no fit)",
        },
        "leakage_statement": (
            "PB115 head is the only fitted estimator and was cross-fit on prompt-disjoint "
            "utkarsh folds in exp249. marginal_logodds/compute_hybrid_delta are deterministic "
            "functions of logits only; temperatures are matched on held-out-fold unlabeled "
            "logits; no labels, no fitted parameter, no outer0 tuning."
        ),
        "paths": paths,
        "diagnostics": diag,
    }
    t = args.meta.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    t.replace(args.meta)
    print(f"meta -> {args.meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
