#!/usr/bin/env python3
"""Prompt-disjoint k=2 validator for newly mined candidate OOF signals.

The in-fold canonical gate can be optimistic: sections 21/34 of docs/STATE.md
show that in-fold k=2 BA does not always transfer to unseen prompts. This
script fits the ensemble weights on the union of the four non-evaluation outer
folds and scores prompt-grouped k=2 balanced accuracy on each held-out outer
fold, using the exact signal order/z-scoring/TS pin of ``canonical_gate.py``.

Usage::

    .venv/bin/python tmp/246_candidate_multisplit.py \
        assets/outputs/q14v5_honest_oof.npy \
        --out assets/outputs/candidate_multisplit_meta.json

Examples (API)::

    >>> score_outer(cg.base_z(), ctx, o1_rows, [])
    {'outer': 'outer1', 'base': 0.61, 'candidate': None, 'npass': False}
    >>> score_outer(z, ctx, o3_rows, ['q14v5'])
    {'outer': 'outer3', 'base': 0.61, 'candidate': 0.66, 'npass': False}
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
SPLITS = ROOT / "assets" / "inputs" / "second_split" / "ntl-lora24-fivefold-training" / "lora24"


def outer_rows(ctx: dict[str, Any], name: str) -> np.ndarray:
    """Return the train-row indices of one prompt-disjoint outer fold.

    Args:
        ctx: context dict from ``canonical_gate.context()``; ``id2row`` maps the
            string train id to its integer row index.
        name: outer fold directory name, one of ``outer0`` .. ``outer4``.

    Returns:
        Integer array of global train row indices whose ids are in that fold's
        ``validation_features.npz``.

    Examples::

        >>> outer_rows(ctx, 'outer0').shape
        (539,)
        >>> outer_rows(ctx, 'outer1')[:3]
        array([12, 45, 67])
    """
    ids = np.load(SPLITS / name / "validation_features.npz", allow_pickle=True)["ids"].tolist()
    return np.array([ctx["id2row"][str(i)] for i in ids], dtype=int)


def fit_weights(
    Z: dict[str, np.ndarray],
    ctx: dict[str, Any],
    fit_rows: np.ndarray,
) -> np.ndarray:
    """Fit cross-fitted ensemble weights on rows outside an evaluation fold.

    Mirrors ``canonical_gate.gate_nm``: TS is pinned at 0.45, all other signal
    weights are non-negative and normalized to the remaining mass, and four
    Nelder-Mead restarts maximize full-group argmax balanced accuracy.

    Args:
        Z: dict of z-scored (N, 18) log-probability signals, keyed by name.
        ctx: canonical context with ``y`` (integer labels) and ``folds``.
        fit_rows: global train row indices available for weight fitting; labels
            of the held-out outer fold must not appear here.

    Returns:
        Float array of shape ``(n_signals, N, 18)``: each signal scaled by its
        fitted weight on every row (the evaluation rows are filled too, using
        weights that never saw them).

    Examples::

        >>> W = fit_weights(cg.base_z(), ctx, fit_rows)
        >>> W.shape
        (12, 2699, 18)
        >>> float(W[:, fit_rows].sum())
        0.0
    """
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in cg.FIX.items() if k in names}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    psum = sum(fixed_idx.values())
    y, folds = ctx["y"], ctx["folds"]
    W = np.zeros((len(names), ctx["N"], cg.K))
    for f in range(5):
        tr = np.intersect1d(np.where(folds != f)[0], fit_rows)
        te = np.setdiff1d(np.where(folds == f)[0], fit_rows)
        if len(te) == 0:
            continue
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
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return W


def k2_score_on_rows(
    W: np.ndarray,
    ctx: dict[str, Any],
    rows: np.ndarray,
    seed_offset: int = 8000,
    n_draws: int = 16,
) -> float:
    """Mean k=2 plain-argmax balanced accuracy on one held-out prompt fold.

    Samples ``min(2, len)`` passages per oracle prompt group present in ``rows``
    for ``n_draws`` independent seeds (the never-touched 8000+ block by default)
    and averages the plain-argmax balanced accuracy, matching the canonical
    protocol of ``scripts/canonical_gate.py``.

    Args:
        W: weighted logits array of shape ``(n_signals, N, 18)``.
        ctx: canonical context holding prompt groups and integer labels.
        rows: global train row indices of the held-out outer fold.
        seed_offset: starting RNG seed; defaults to 8000 (fresh evaluation).
        n_draws: number of independent subsamples to average.

    Returns:
        Mean balanced accuracy over the ``n_draws`` prompt-grouped draws.

    Examples::

        >>> k2_score_on_rows(W, ctx, o1_rows, seed_offset=8000, n_draws=16)
        0.7472
        >>> k2_score_on_rows(W, ctx, o3_rows, n_draws=4)
        0.7884
    """
    te = np.sort(rows)
    logits = np.sum(W[:, te], axis=0)
    grp = cg.k2_groups(te, ctx)
    accs: list[float] = []
    for sd in range(seed_offset, seed_offset + n_draws):
        s = cg.sample(grp, sd)
        loc = np.array([np.where(te == r)[0][0] for r in s])
        accs.append(float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1))))
    return float(np.mean(accs))


def score_outer(
    base: dict[str, np.ndarray],
    ctx: dict[str, Any],
    rows: np.ndarray,
    candidates: list[np.ndarray] | None,
) -> dict[str, Any]:
    """Score base-only and base+candidates on one prompt-disjoint outer fold.

    Args:
        base: base z-scored signals from ``canonical_gate.base_z()``.
        ctx: canonical context.
        rows: held-out outer-fold train rows.
        candidates: optional list of z-scored (N, 18) candidate signals; when
            provided a second fit/score is performed with them appended as
            ``C0``, ``C1``, ... .

    Returns:
        Dict with ``base``, ``candidate`` score (or None), ``gain`` and
        ``npass`` (candidate >= 0.765).

    Examples::

        >>> score_outer(base, ctx, o1_rows, None)['candidate'] is None
        True
        >>> score_outer(base, ctx, o4_rows, [z1, z2])['npass']
        False
    """
    fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
    base_score = k2_score_on_rows(fit_weights(base, ctx, fit_rows), ctx, rows)
    result: dict[str, Any] = {
        "n_rows": int(len(rows)),
        "base": base_score,
        "candidate": None,
        "npass": False,
    }
    if candidates:
        trial = dict(base)
        for i, signal in enumerate(candidates):
            trial[f"C{i}"] = signal
        cand_score = k2_score_on_rows(fit_weights(trial, ctx, fit_rows), ctx, rows)
        result["candidate"] = cand_score
        result["gain"] = cand_score - base_score
        result["npass"] = bool(cand_score >= 0.765)
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: validate one or more candidate OOF matrices on outer1-4.

    Args:
        argv: optional argument list; defaults to ``sys.argv[1:]``. Supports
            candidate ``.npy`` paths, ``--out`` meta path and ``--draws`` count.

    Returns:
        Process exit code: 0 on success, 2 on input/data error.

    Examples::

        >>> main(['assets/outputs/q14v5_honest_oof.npy'])
        0
        >>> main(['--help'])
        0
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("signals", nargs="*", type=Path, help="candidate OOF .npy (CLASSES order)")
    parser.add_argument("--out", type=Path, default=OUT / "candidate_multisplit_meta.json")
    parser.add_argument("--draws", type=int, default=16)
    args = parser.parse_args(argv)

    ctx = cg.context()
    base = cg.base_z(ctx)
    report: dict[str, Any] = {
        "protocol": "k2_plain_argmax_oracle_groups_fresh_seeds_8000",
        "baseline_ref": cg.REF,
        "candidates": {},
    }
    for path in args.signals:
        signal = np.asarray(np.load(path), dtype=float)
        if signal.shape != (ctx["N"], cg.K) or not np.isfinite(signal).all():
            print(f"ERROR: {path}: bad shape/finiteness {signal.shape}", file=sys.stderr)
            return 2
        z = cg.normz(signal)
        folds: dict[str, Any] = {}
        for name in ("outer1", "outer2", "outer3", "outer4"):
            rows = outer_rows(ctx, name)
            folds[name] = score_outer(base, ctx, rows, z)
        scores = [v["candidate"] for v in folds.values()]
        report["candidates"][path.stem] = {
            "folds": folds,
            "mean": float(np.mean(scores)),
            "min": float(np.min(scores)),
            "npass": int(sum(v["npass"] for v in folds.values())),
        }
        print(
            f"{path.stem}: mean={report['candidates'][path.stem]['mean']:.6f} "
            f"npass={report['candidates'][path.stem]['npass']}/4",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
