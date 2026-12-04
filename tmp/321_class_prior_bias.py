#!/usr/bin/env python3
"""Cross-fitted per-class additive logit bias for unbalanced-class k=2 BA.

Balanced accuracy is macro recall. The canonical k=2 gate samples 2 rows per
prompt from the factorial train (150 prompts x 18 models), so each draw is
almost class-balanced, while the REAL test has 1-3 passages per prompt with
unequal class counts. This script tests whether an 18-dimensional additive
bias b[c] on the weighted logits - fitted ONLY on the fit folds (never the
evaluated fold's labels, never outer0), by minimising a class-conditional
(macro) multiclass logloss on k=2 subsampled fit draws - lifts k=2 BA.

This is deliberately distinct from the rejected global temperature sweeps
(a single scalar) and per-class signal-weight stacks (per-class rescaling of
each signal): here one shared additive offset per class is learned once per
cross-fit split from fit-fold labels only.

Pre-declared design (no evaluation-seed or outer0 tuning):
  * L2 shrinkage lambda in {0.0, 0.1, 1.0}
  * bias fit draws = seeds 100..115 (16 draws), never an evaluation seed
  * evaluation seed blocks: canonical 0-15, FRESH 8000-8015, FRESH 16000-16015
  * prompt-disjoint outer1-4 with FRESH 8000-8015, weights AND bias fit on the
    union of the other four outer folds, with outer0 rows excluded from the
    bias fit in every split (outer0 is the clean reference guard)
  * signal sets = the four pre-declared combos of tmp/259 (base12, pb115,
    alt_full of section 45, glm_full of section 50)

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/321_class_prior_bias.py

Examples (API)::

    >>> lam_grid()
    [0.0, 0.1, 1.0]
    >>> len(fit_seeds())
    16
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
warnings.filterwarnings("ignore")

# Pre-declared, immutable design constants.
LAMBDAS = [0.0, 0.1, 1.0]
BIAS_SEED_START = 100
BIAS_SEED_COUNT = 16
BLOCKS = {
    "canonical_0_15": (0, 16),
    "fresh_8000_15": (8000, 16),
    "fresh_16000_15": (16000, 16),
}
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")
PASS_BAR = 0.765


def lam_grid() -> list[float]:
    """Return the pre-declared L2 grid.

    Examples::

        >>> lam_grid()
        [0.0, 0.1, 1.0]
    """
    return list(LAMBDAS)


def fit_seeds() -> np.ndarray:
    """Return the fixed RNG seeds used to fit the bias (never eval seeds).

    Examples::

        >>> len(fit_seeds())
        16
    """
    return np.arange(BIAS_SEED_START, BIAS_SEED_START + BIAS_SEED_COUNT)


def _load_mod(name: str, path: Path) -> Any:
    """Import a numbered tmp helper module under a private name.

    Args:
        name: private module name registered in ``sys.modules``.
        path: absolute path of the helper script.

    Returns:
        The imported module object.

    Examples::

        >>> _load_mod('x', ROOT / 'tmp' / '259_seed_ci.py').combos()['base12']
        []
    """
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_weights_all(
    Z: dict[str, np.ndarray], ctx: dict[str, Any], fit_rows: np.ndarray
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Cross-fit ensemble weights and return weighted logits for ALL rows.

    Mirrors ``canonical_gate.gate_nm``: for utkarsh fold f the weights are fit
    by 4 Nelder-Mead restarts on ``fit_rows`` outside f (TS pinned at 0.45),
    then applied to every row of fold f. With ``fit_rows = all rows`` the
    result is bit-identical to ``gate_nm``; for an outer evaluation it matches
    ``tmp/246.fit_weights`` on that fold's held-out rows while also providing
    properly cross-fitted logits on the fit rows for the bias fit.

    Args:
        Z: dict of row-wise z-scored (N, 18) signals.
        ctx: canonical gate context.
        fit_rows: global row indices on which weights may be fit.

    Returns:
        Tuple ``(W, ws)`` where ``W`` has shape ``(n_signals, N, 18)`` and
        ``ws[f]`` is the fitted weight vector for utkarsh fold f.

    Examples::

        >>> W, ws = fit_weights_all(cg.base_z(), cg.context(), np.arange(2699))
        >>> W.shape
        (12, 2699, 18)
    """
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in cg.FIX.items() if k in names}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    psum = sum(fixed_idx.values())
    y, folds = ctx["y"], ctx["folds"]
    n = ctx["N"]
    W = np.zeros((len(names), n, cg.K), dtype=float)
    ws: dict[int, np.ndarray] = {}
    for f in range(5):
        fold_rows = np.where(folds == f)[0]
        tr = np.intersect1d(np.where(folds != f)[0], fit_rows)
        xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v: np.ndarray, tr: np.ndarray = tr, xtr: np.ndarray = xtr) -> float:
            w = cg.build_w(names, v, fixed_idx, psum)
            return -balanced_accuracy_score(y[tr], np.tensordot(w, xtr, axes=1).argmax(1))

        best, best_val = None, -1.0
        for seed in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > best_val:
                best_val, best = -rr.fun, cg.build_w(names, rr.x, fixed_idx, psum)
        if best is None:
            raise RuntimeError("Nelder-Mead produced no usable weights")
        ws[f] = best
        for i, k in enumerate(names):
            W[i][fold_rows] = best[i] * Z[k][fold_rows]
    return W, ws


def logits_from_weights(
    ws: np.ndarray,
    Z: dict[str, np.ndarray],
    rows: np.ndarray,
    names: list[str],
) -> np.ndarray:
    """Apply one fitted weight vector to a set of rows.

    Args:
        ws: weight vector of length ``len(names)``.
        Z: dict of z-scored signals.
        rows: global row indices.
        names: signal order used when fitting ``ws``.

    Returns:
        Weighted logits of shape ``(len(rows), 18)``.

    Examples::

        >>> names = list(cg.base_z().keys())
        >>> w = np.ones(len(names)) / len(names)
        >>> logits_from_weights(w, cg.base_z(), np.arange(3), names).shape
        (3, 18)
    """
    return np.tensordot(ws, np.stack([Z[k][rows] for k in names], axis=0), axes=1)


def fit_bias(
    L: np.ndarray,
    ctx: dict[str, Any],
    bias_rows: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Fit an 18-vector additive class bias by macro logloss on k=2 fit draws.

    The fit rows are restricted by the caller to fit-fold rows with every
    outer0 row removed. Each fit draw samples 2 rows per prompt group from
    those rows, exactly like the k=2 gate. The objective is the class-mean
    (macro) multiclass cross-entropy plus ``lam * ||b||^2``, centred so that
    the softmax-shift null direction is removed.

    Args:
        L: cross-fitted weighted logits of shape (N, 18).
        ctx: canonical gate context (labels, prompt groups).
        bias_rows: global row indices eligible for bias fitting.
        lam: pre-declared L2 shrinkage coefficient.

    Returns:
        Centred float vector of shape (18,).

    Examples::

        >>> ctx = cg.context()
        >>> L = cg.base_reference(ctx)
        >>> b = fit_bias(L, ctx, np.where(ctx['folds'] != 0)[0], 0.1)
        >>> b.shape, abs(float(b.sum())) < 1e-9
        ((18,), True)
    """
    y = ctx["y"]
    sampled: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for sd in fit_seeds():
        s = cg.sample(cg.k2_groups(bias_rows, ctx), int(sd))
        sampled.append(s)
        labels.append(y[s])
    Ls = np.concatenate([L[s] for s in sampled], axis=0)
    ys = np.concatenate(labels, axis=0)
    nrow = len(ys)
    counts = np.bincount(ys, minlength=cg.K).astype(float)
    present = counts > 0
    row_w = 1.0 / (counts[ys] * float(present.sum()))
    ridx = np.arange(nrow)

    def obj_grad(b_free: np.ndarray) -> tuple[float, np.ndarray]:
        b = b_free - b_free.mean()
        z = Ls + b
        p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
        ce = -np.log(np.clip(p[ridx, ys], 1e-15, 1.0))
        val = float((ce * row_w).sum() + lam * (b**2).sum())
        onehot = np.zeros_like(p)
        onehot[ridx, ys] = 1.0
        g = ((p - onehot) * row_w[:, None]).sum(axis=0)
        g -= g.mean()
        g += 2.0 * lam * b
        g -= g.mean()
        return val, g

    r = minimize(
        obj_grad,
        np.zeros(cg.K),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-10},
    )
    b = r.x - r.x.mean()
    return b


def k2_score(
    L_rows: np.ndarray,
    ctx: dict[str, Any],
    rows: np.ndarray,
    seed_start: int,
    n_draws: int,
    b: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Mean k=2 plain-argmax BA over a contiguous seed block.

    Args:
        L_rows: weighted logits of shape ``(len(rows), 18)``, already aligned
            to ``np.sort(rows)``.
        ctx: gate context.
        rows: global row indices to evaluate (order is irrelevant).
        seed_start: first RNG seed (inclusive).
        n_draws: number of consecutive seeds.
        b: optional additive class bias applied to logits.

    Returns:
        ``(mean, per_seed_array)`` with one BA per seed; the per-fold entry in
        the meta is the mean component.

    Examples::

        >>> ctx = cg.context()
        >>> te = np.where(ctx['folds'] == 0)[0]
        >>> L = cg.base_reference(ctx)[te]
        >>> m, a = k2_score(L, ctx, te, 0, 2)
        >>> a.shape
        (2,)
    """
    te = np.sort(rows)
    if L_rows.shape != (len(te), cg.K):
        raise ValueError(f"logits shape {L_rows.shape} != {(len(te), cg.K)}")
    logits = L_rows if b is None else L_rows + b
    grp = cg.k2_groups(te, ctx)
    accs = np.zeros(n_draws, dtype=float)
    for sd in range(seed_start, seed_start + n_draws):
        s = cg.sample(grp, sd)
        loc = np.array([np.where(te == r)[0][0] for r in s], dtype=int)
        accs[sd - seed_start] = float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1)))
    return float(accs.mean()), accs


def _cell(per_fold: dict[str, float], deltas: dict[str, float] | None = None) -> dict[str, Any]:
    """Build a report cell with mean / per-fold means / npass.

    Args:
        per_fold: mapping fold name to mean BA.
        deltas: optional per-fold delta vs the no-bias control.

    Returns:
        JSON-serialisable cell dict.

    Examples::

        >>> c = _cell({'f0': 0.8, 'f1': 0.7})
        >>> c['npass']
        1
    """
    vals = list(per_fold.values())
    cell: dict[str, Any] = {
        "mean": float(np.mean(vals)),
        "per_fold": {k: float(v) for k, v in per_fold.items()},
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "npass": int(sum(v >= PASS_BAR for v in vals)),
        "n_folds": len(vals),
    }
    if deltas is not None:
        cell["delta_per_fold"] = {k: float(v) for k, v in deltas.items()}
    return cell


def main(argv: list[str] | None = None) -> int:
    """Run the full pre-declared experiment and write the atomic meta.

    Args:
        argv: optional args (only ``--out`` is accepted).

    Returns:
        0 on success, 2 on assertion/data failure.

    Examples::

        >>> main(['--out', '/tmp/cpr.json'])
        0
    """
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT / "class_prior_correction_meta.json")
    args = p.parse_args(argv)

    ctx = cg.context()
    base = cg.base_z(ctx)
    ms = _load_mod("ms246", ROOT / "tmp" / "246_candidate_multisplit.py")
    sc = _load_mod("sc259", ROOT / "tmp" / "259_seed_ci.py")
    cands = sc.load_signals()
    combos = sc.combos()
    n = ctx["N"]

    # Known-value check: base12 control MUST reproduce REF bit-for-bit. Other
    # combos are recorded with a soft tolerance because Nelder-Mead's path can
    # differ with signal order (their published gates are order-dependent).
    known = {
        "base12": (cg.REF, 1e-9, True),
        "pb115": (0.7501685093597624, 1e-6, False),
        "glm_pb115": (0.7618706074443666, 2e-3, False),
        "alt_full": (0.779639070442992, 2e-3, False),
        "glm_full": (0.7794527606760296, 2e-3, False),
    }
    report: dict[str, Any] = {
        "protocol": (
            "per-class additive bias on cross-fitted weighted logits; macro class-conditional "
            "logloss on k=2 fit draws; fit folds only, outer0 rows excluded from every bias fit; "
            "never the evaluated fold's labels (the SAME fold-fitted weights are used for both "
            "the bias fit and the evaluation); no evaluation-seed tuning"
        ),
        "baseline_ref": cg.REF,
        "lambda_grid": lam_grid(),
        "bias_fit_seeds": [int(x) for x in fit_seeds()],
        "eval_blocks": BLOCKS,
        "outer_folds": list(OUTER_FOLDS),
        "pass_bar": PASS_BAR,
        "signal_sets": {},
        "assertions": {},
    }

    outer_fold_rows = {name: ms.outer_rows(ctx, name) for name in OUTER_FOLDS}
    all_rows = np.arange(n)

    for label, names in combos.items():
        Z = dict(base)
        for nm in names:
            Z[nm] = cands[nm]
        znames = list(Z.keys())

        # Fold-fitted weights. With all_rows these equal gate_nm exactly; the
        # in-fold bias is fit with ws[f] (trained on folds != f), so no label
        # from the evaluated fold f enters either the bias or its evaluation.
        _, ws_in = fit_weights_all(Z, ctx, all_rows)
        L_fold: dict[int, np.ndarray] = {}
        L_tr: dict[int, np.ndarray] = {}
        tr_rows: dict[int, np.ndarray] = {}
        for f in range(5):
            te = np.where(ctx["folds"] == f)[0]
            tr = np.where(ctx["folds"] != f)[0]
            tr_rows[f] = tr
            L_fold[f] = logits_from_weights(ws_in[f], Z, te, znames)
            L_full = np.zeros((n, cg.K), dtype=float)
            L_full[tr] = logits_from_weights(ws_in[f], Z, tr, znames)
            L_tr[f] = L_full

        # Control arm (b = 0) must reproduce the canonical published gates.
        s0, c0 = BLOCKS["canonical_0_15"]
        ctrl_fold = {
            f"fold{f}": k2_score(L_fold[f], ctx, np.where(ctx["folds"] == f)[0], s0, c0)[0]
            for f in range(5)
        }
        ctrl_mean = float(np.mean(list(ctrl_fold.values())))
        ref, tol, hard = known[label]
        diff = abs(ctrl_mean - ref)
        report["assertions"][f"{label}_control_canonical"] = {
            "value": ctrl_mean,
            "expected": ref,
            "abs_diff": diff,
            "pass": bool(diff <= tol),
            "hard_assert": bool(hard),
        }
        if hard and diff > tol:
            print(f"ASSERT FAIL {label} control {ctrl_mean:.9f} vs {ref:.9f}", file=sys.stderr)
            return 2

        set_report: dict[str, Any] = {"signals": names, "control": {}, "lambda": {}}

        # --- in-fold blocks -------------------------------------------------
        for block_name, (s0, c0) in BLOCKS.items():
            ctrl_pf = {
                f"fold{f}": k2_score(L_fold[f], ctx, np.where(ctx["folds"] == f)[0], s0, c0)[0]
                for f in range(5)
            }
            set_report["control"][block_name] = _cell(ctrl_pf)
            for lam in lam_grid():
                pf: dict[str, float] = {}
                dl: dict[str, float] = {}
                bs: dict[str, np.ndarray] = {}
                for f in range(5):
                    te = np.where(ctx["folds"] == f)[0]
                    bias_rows = tr_rows[f][~ctx["m0"][tr_rows[f]]]
                    b = fit_bias(L_tr[f], ctx, bias_rows, lam)
                    bs[f"fold{f}"] = b
                    pf[f"fold{f}"] = k2_score(L_fold[f], ctx, te, s0, c0, b)[0]
                    dl[f"fold{f}"] = pf[f"fold{f}"] - ctrl_pf[f"fold{f}"]
                cell = _cell(pf, dl)
                cell["bias_l2_norm_mean"] = float(np.mean([np.linalg.norm(b) for b in bs.values()]))
                cell["bias_vectors"] = {k: v.tolist() for k, v in bs.items()}
                set_report["lambda"][f"{block_name}|lam={lam}"] = cell

        # --- prompt-disjoint outer1-4, FRESH seeds --------------------------
        s0, c0 = BLOCKS["fresh_8000_15"]
        ctrl_outer: dict[str, float] = {}
        W_outer: dict[str, np.ndarray] = {}
        for name in OUTER_FOLDS:
            rows = outer_fold_rows[name]
            fit_rows = np.setdiff1d(all_rows, rows)
            W_o, _ = fit_weights_all(Z, ctx, fit_rows)
            W_outer[name] = W_o
            L_o = np.sum(W_o, axis=0)
            # Sanity: on held-out rows this must match tmp/246's weighting.
            msW = ms.fit_weights(Z, ctx, fit_rows)
            amax = float(np.max(np.abs(np.sum(msW[:, rows], axis=0) - L_o[rows])))
            report["assertions"].setdefault(f"{label}_{name}_weight_match", amax)
            ctrl_outer[name] = k2_score(L_o[np.sort(rows)], ctx, rows, s0, c0)[0]
        set_report["control"]["outer1_4_fresh_8000_15"] = _cell(ctrl_outer)

        for lam in lam_grid():
            pf: dict[str, float] = {}
            dl: dict[str, float] = {}
            bs: dict[str, np.ndarray] = {}
            for name in OUTER_FOLDS:
                rows = outer_fold_rows[name]
                fit_rows = np.setdiff1d(all_rows, rows)
                bias_rows = fit_rows[~ctx["m0"][fit_rows]]
                L_o = np.sum(W_outer[name], axis=0)
                b = fit_bias(L_o, ctx, bias_rows, lam)
                bs[name] = b
                pf[name] = k2_score(L_o[np.sort(rows)], ctx, rows, s0, c0, b)[0]
                dl[name] = pf[name] - ctrl_outer[name]
            cell = _cell(pf, dl)
            cell["bias_l2_norm_mean"] = float(np.mean([np.linalg.norm(b) for b in bs.values()]))
            cell["bias_vectors"] = {k: v.tolist() for k, v in bs.items()}
            set_report["lambda"][f"outer1_4_fresh_8000_15|lam={lam}"] = cell

        report["signal_sets"][label] = set_report
        gains = [
            set_report["lambda"][k]["mean"] - set_report["control"][k.split("|")[0]]["mean"]
            for k in set_report["lambda"]
        ]
        print(f"{label:10s} ctrl={ctrl_mean:.6f} best_lambda_gain={max(gains):+.6f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
