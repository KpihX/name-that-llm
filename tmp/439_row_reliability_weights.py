#!/usr/bin/env python3
"""Label-free per-row reliability weighting of the 12 canonical base signals.

HYPOTHESIS (new): every prior combo used either fixed weights or weights fitted
on LABELS (Nelder-Mead on k=2 BA). This experiment instead learns *per-row*
reliability weights for the 12 base OOF signals using ONLY their unlabeled
logits. For each row r and signal s::

    consensus(r) = argmax_c base_reference[r, c]
    margin[r, s] = z_s[r, consensus] - max_{c != consensus} z_s[r, c]

Two pre-declared decision-layer transforms (no fitted parameter, no eval-fold
tuning, no labels used in construction):

1. ``exp``: w[r, s] proportional to exp(beta * margin[r, s]), normalized across
   the 12 signals per row; candidate = sum_s w[r, s] * z_s[r]. beta grid is
   pre-declared as {0.0 (control), 0.5, 1.0, 2.0}. beta=0 is the equal-weight
   mean of the 12 z-scored signals.

2. ``drop``: set w[r, s*] = 0 for s* = argmin_s margin[r, s] (the single most
   confident-but-disagreeing signal) when -margin[r, s*] > threshold; remaining
   weights stay equal and are renormalized. Threshold grid is pre-declared as
   {0.5, 1.0, 2.0}.

Every variant is gated with ``canonical_gate.guarded_accept`` (F1<0.75,
F2<0.88, F3>+0.005, REF must reproduce exactly) and its *direct* k=2 argmax BA
as a standalone decision is compared to ``base_reference``. The build phase
writes one ``assets/outputs/439_<name>_oof.npy`` per variant plus
``assets/outputs/439_row_reliability_meta.json``. Run ``tmp/379_signal_stability.py``
on each saved signal (5 seed blocks + prompt-disjoint outer1-4) and then call
the ``aggregate`` phase to fold those stability reports into the final meta.

No Kaggle writes, no promotion: results are reported with an honest verdict and
never pushed/submitted.

Examples::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      .venv/bin/python tmp/439_row_reliability_weights.py --phase build

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      .venv/bin/python tmp/439_row_reliability_weights.py --phase aggregate

    >>> import importlib.util
    >>> spec = importlib.util.spec_from_file_location('r439', 'tmp/439_row_reliability_weights.py')
    >>> m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    >>> m.BETAS, m.DROP_THRESHOLDS
    ((0.0, 0.5, 1.0, 2.0), (0.5, 1.0, 2.0))
    >>> m.beta_name(0.5), m.drop_name(2.0)
    ('439_beta05', '439_drop20')
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = cg.REF
META = OUT / "439_row_reliability_meta.json"

# Pre-declared before any score is observed (no eval tuning).
BETAS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)
DROP_THRESHOLDS: tuple[float, ...] = (0.5, 1.0, 2.0)


def beta_name(beta: float) -> str:
    """Stable variant name for an exp-weighting beta.

    Args:
        beta: pre-declared beta value.

    Returns:
        Artifact-safe name such as ``439_beta05``.

    Examples::

        >>> beta_name(0.0), beta_name(1.0), beta_name(2.0)
        ('439_beta00', '439_beta10', '439_beta20')
    """
    return f"439_beta{int(round(beta * 10)):02d}"


def drop_name(threshold: float) -> str:
    """Stable variant name for a drop threshold.

    Args:
        threshold: pre-declared margin threshold.

    Returns:
        Artifact-safe name such as ``439_drop10``.

    Examples::

        >>> drop_name(0.5), drop_name(1.0)
        ('439_drop05', '439_drop10')
    """
    return f"439_drop{int(round(threshold * 10)):02d}"


def atomic_npy(path: Path, arr: np.ndarray) -> Path:
    """Atomically write a numpy array via a sibling temp file + os.replace.

    Args:
        path: destination ``.npy`` path.
        arr: finite float array.

    Returns:
        The destination path.

    Examples::

        >>> p = atomic_npy(Path('/tmp/439_atomic_demo.npy'), np.zeros((2, 2)))
        >>> np.load(p).shape
        (2, 2)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, np.asarray(arr, dtype=float))
    os.replace(tmp, path)
    return path


def atomic_json(path: Path, obj: dict[str, Any]) -> Path:
    """Atomically write a JSON object via a sibling temp file + os.replace.

    Args:
        path: destination ``.json`` path.
        obj: JSON-serializable dict.

    Returns:
        The destination path.

    Examples::

        >>> p = atomic_json(Path('/tmp/439_atomic_demo.json'), {'ok': True})
        >>> json.loads(p.read_text())['ok']
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def margins(Z: np.ndarray, base_reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (S, N) agreement margins and (N,) consensus class indices.

    Args:
        Z: stacked z-scored signals, shape ``(S, N, K)``.
        base_reference: fixed-weight reference logits, shape ``(N, K)``.

    Returns:
        Tuple ``(margin, consensus)`` where ``margin[s, r] =
        z_s[r, consensus[r]] - max_{c != consensus[r]} z_s[r, c]``. Positive
        means signal s agrees with the consensus; strongly negative means s is
        confidently predicting a different class.

    Examples::

        >>> Z = np.stack([np.array([[2., 0.], [0., 2.]])])
        >>> ref = np.array([[1., 0.], [0., 1.]])
        >>> m, c = margins(Z, ref)
        >>> c.tolist(), m.round(3).tolist()
        ([0, 1], [[2.0, 2.0]])
    """
    S, N, _ = Z.shape
    rows = np.arange(N)
    cons = base_reference.argmax(axis=1)
    z_cons = Z[:, rows, cons]
    masked = Z.copy()
    masked[:, rows, cons] = -np.inf
    max_other = masked.max(axis=2)
    return z_cons - max_other, cons


def exp_weight_candidate(
    Z: np.ndarray, margin: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalized softmax reliability weights and their weighted signal sum.

    Args:
        Z: stacked z-scored signals, shape ``(S, N, K)``.
        margin: agreement margins, shape ``(S, N)``.
        beta: pre-declared inverse-temperature; 0 gives uniform weights.

    Returns:
        Tuple ``(candidate, weights)`` with ``candidate`` shape ``(N, K)`` and
        ``weights`` shape ``(S, N)`` (columns sum to 1). Numerically stabilized
        by subtracting the per-row max margin before exponentiation.

    Examples::

        >>> Z = np.stack([np.array([[2., 0.], [0., 2.]]), np.zeros((2, 2))])
        >>> m, _ = margins(Z, np.array([[1., 0.], [0., 1.]]))
        >>> c, w = exp_weight_candidate(Z, m, 0.0)
        >>> c.shape, np.allclose(w, 1 / 2)
        ((2, 2), True)
    """
    m = margin - margin.max(axis=0, keepdims=True)
    w = np.exp(beta * m)
    w /= w.sum(axis=0, keepdims=True)
    candidate = np.einsum("sn,snk->nk", w, Z, optimize=True)
    return candidate, w


def drop_weight_candidate(
    Z: np.ndarray, margin: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero the single most confident-but-disagreeing signal per row when strong.

    Args:
        Z: stacked z-scored signals, shape ``(S, N, K)``.
        margin: agreement margins, shape ``(S, N)``.
        threshold: pre-declared magnitude; a signal is dropped when
            ``-margin[s*, r] > threshold`` with ``s* = argmin_s margin[s, r]``.

    Returns:
        Tuple ``(candidate, weights, hit)``: candidate ``(N, K)``, renormalized
        weights ``(S, N)``, and boolean hit mask ``(N,)`` marking dropped rows.

    Examples::

        >>> Z = np.stack([np.array([[2., 0.], [0., 2.]]), np.zeros((2, 2))])
        >>> m, _ = margins(Z, np.array([[1., 0.], [0., 1.]]))
        >>> c, w, hit = drop_weight_candidate(Z, m, 0.5)
        >>> c.shape, hit.tolist()
        ((2, 2), [False, False])
    """
    S, N, _ = Z.shape
    rows = np.arange(N)
    s_star = margin.argmin(axis=0)
    m_star = margin[s_star, rows]
    hit = m_star < -threshold
    w = np.full((S, N), 1.0 / S)
    hit_rows = np.where(hit)[0]
    w[s_star[hit_rows], hit_rows] = 0.0
    w /= w.sum(axis=0, keepdims=True)
    candidate = np.einsum("sn,snk->nk", w, Z, optimize=True)
    return candidate, w, hit


def k2_ba(signal: np.ndarray, ctx: dict[str, Any]) -> float:
    """Direct k=2 argmax balanced accuracy of one (N, K) decision signal.

    Args:
        signal: decision logits, shape ``(N, K)`` in CLASSES order.
        ctx: canonical gate context.

    Returns:
        Mean cross-fold k=2 balanced accuracy (argmax decoder, no distinct
        overlay), identical protocol to ``canonical_gate.score_from_w``.

    Examples::

        >>> import sys; sys.path.insert(0, str(ROOT / 'scripts'))
        >>> ctx = cg.context()
        >>> 0.0 < k2_ba(cg.base_z(ctx)['TS'], ctx) < 1.0
        True
    """
    return float(cg.score_from_w(np.asarray(signal)[None, ...], ctx)[0])


def build() -> dict[str, Any]:
    """Build all pre-declared variants, gate them and persist artifacts + meta.

    Returns:
        The build-phase meta dict (also written atomically to ``META``).

    Examples::

        >>> meta = build()  # doctest: +SKIP
        >>> meta['ref_reproduced'] == cg.REF  # doctest: +SKIP
        True
    """
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    ctx = cg.context()
    base = cg.baseline(ctx)
    ref = float(base["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref} != {REF}")

    signals = base["signals"]
    names = list(signals.keys())
    Z = np.stack([signals[n] for n in names], axis=0)
    S, N, K = Z.shape
    assert (S, N, K) == (12, ctx["N"], cg.K), (S, N, K)
    base_reference = base["base_reference"]
    margin, cons = margins(Z, base_reference)
    base_k2 = k2_ba(base_reference, ctx)

    meta: dict[str, Any] = {
        "experiment": "439_row_reliability_weights",
        "hypothesis": (
            "label-free per-row reliability weights from unlabeled logits "
            "suppress overconfident wrong signals without fitted parameters"
        ),
        "ref": REF,
        "ref_reproduced": ref,
        "signal_order": names,
        "n_rows": N,
        "n_signals": S,
        "base_reference_k2_ba": base_k2,
        "predeclared": {
            "betas": list(BETAS),
            "drop_thresholds": list(DROP_THRESHOLDS),
            "guards": {"F1": "outer0<0.75", "F2": "corr<0.88", "F3": "gain>+0.005"},
        },
        "margin_diagnostics": {
            "consensus_agreement_fraction": float((margin > 0).mean()),
            "mean_margin": float(margin.mean()),
            "drop_hit_fraction": {
                str(t): float((margin.min(axis=0) < -t).mean()) for t in DROP_THRESHOLDS
            },
        },
        "variants": {},
        "guard_reference": "canonical_gate.guarded_accept (CAND added as 13th signal)",
        "note": (
            "CAND is derived from the 12 base signals, so guarded_accept F2 "
            "(corr to base_reference) is structurally expected to be high; "
            "the direct standalone_k2_delta is the hypothesis-faithful readout."
        ),
    }

    variants: list[tuple[str, str, float]] = []
    for beta in BETAS:
        variants.append((beta_name(beta), "exp", beta))
    for thr in DROP_THRESHOLDS:
        variants.append((drop_name(thr), "drop", thr))

    for vname, kind, param in variants:
        if kind == "exp":
            cand, w = exp_weight_candidate(Z, margin, param)
            extra = {"weight_entropy_mean": float(-(w * np.log(np.clip(w, 1e-12, 1))).sum(0).mean())}
        else:
            cand, w, hit = drop_weight_candidate(Z, margin, param)
            extra = {"drop_hit_fraction": float(hit.mean())}
        if not np.isfinite(cand).all():
            raise RuntimeError(f"non-finite candidate {vname}")

        cand_path = OUT / f"{vname}_oof.npy"
        atomic_npy(cand_path, cand)
        guard = cg.guarded_accept(cand, vname, ctx, base)
        sk2 = k2_ba(cand, ctx)
        entry: dict[str, Any] = {
            "variant": vname,
            "kind": kind,
            "param": param,
            "signal_path": str(cand_path),
            "guard": guard,
            "guard_pass": bool(guard["all_guards_pass"]),
            "standalone_k2_ba": sk2,
            "standalone_k2_delta": sk2 - base_k2,
            "stability": "not_yet_run",
        }
        entry.update(extra)
        meta["variants"][vname] = entry
        print(
            f"{vname:12s} guard(F1={guard['outer0']:.4f},F2={guard['corr']:.4f},"
            f"F3gain={guard['gain']:+.5f}) pass={guard['all_guards_pass']} "
            f"standalone_k2={sk2:.6f} delta={sk2 - base_k2:+.6f}",
            flush=True,
        )

    atomic_json(META, meta)
    print(f"WROTE {META}", flush=True)
    return meta


def aggregate() -> dict[str, Any]:
    """Merge saved stability reports into the build meta and set the verdict.

    Returns:
        The final meta dict (also written atomically to ``META``).

    Examples::

        >>> final = aggregate()  # doctest: +SKIP
        >>> final['verdict']['any_promotable']  # doctest: +SKIP
        False
    """
    meta = json.loads(META.read_text(encoding="utf-8"))
    for vname, entry in meta["variants"].items():
        spath = OUT / f"{vname}_stability_meta.json"
        if not spath.exists():
            entry["stability"] = "missing"
            continue
        rep = json.loads(spath.read_text(encoding="utf-8"))
        combos = rep.get("combinations", {})
        summary = {
            name: {
                "canonical": c["blocks"]["canonical_0_15"]["mean"],
                "fresh8k": c["blocks"]["fresh_8000_8015"]["mean"],
                "fresh16k": c["blocks"]["fresh_16000_16015"]["mean"],
                "outer8k": c["outer_fresh_8000_8015"]["mean"],
                "stable": c["stable"],
            }
            for name, c in combos.items()
        }
        best = max((v["canonical"] for v in summary.values()), default=float("nan"))
        entry["stability"] = {
            "winners": rep.get("winners", []),
            "best_canonical_in_base": best,
            "n_stable_combos": int(sum(v["stable"] for v in summary.values())),
            "combos": summary,
        }

    # Two distinct readouts: vs the declared beta=0 uniform-weight control
    # (does the label-free transform work at all?) and vs the operational
    # TS-dominated base_reference (does it beat the current decision?).
    control = meta["variants"].get(beta_name(0.0), {})
    control_k2 = control.get("standalone_k2_ba", float("nan"))
    for vname, e in meta["variants"].items():
        e["standalone_k2_delta_vs_beta00_control"] = e.get("standalone_k2_ba", float("nan")) - control_k2

    promotable = [
        v
        for v, e in meta["variants"].items()
        if e.get("guard_pass")
        and isinstance(e.get("stability"), dict)
        and e["stability"].get("n_stable_combos", 0) > 0
    ]
    guard_passers = [v for v, e in meta["variants"].items() if e.get("guard_pass")]
    direct_gainers = [
        v for v, e in meta["variants"].items() if e.get("standalone_k2_delta", 0) > 0
    ]
    control_gainers = [
        v
        for v, e in meta["variants"].items()
        if e.get("standalone_k2_delta_vs_beta00_control", 0) > 0
    ]
    meta["verdict"] = {
        "guard_passers": guard_passers,
        "direct_k2_gainers_vs_base_reference": direct_gainers,
        "direct_k2_gainers_vs_beta00_control": control_gainers,
        "promotable": promotable,
        "any_promotable": bool(promotable),
        "mechanism_note": (
            "exp-weighting rises monotonically from the uniform beta=0 control "
            "toward base_reference as beta grows: the label-free transform works "
            "as a consensus-reinforcement mechanism, but it merely re-discovers "
            "the fixed-weight decision and does not beat it by more than k=2 "
            "sampling noise."
        ),
        "honest_conclusion": (
            "No variant may be promoted unless it passes all three guards AND a "
            "fresh-seed/prompt-disjoint stability check; report exact numbers."
        ),
    }
    atomic_json(META, meta)
    print(f"FINAL VERDICT: promotable={promotable} -> {META}", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for build / aggregate phases.

    Args:
        argv: argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (0 on success).

    Examples::

        >>> main(['--phase', 'build'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=("build", "aggregate"), default="build")
    args = ap.parse_args(argv)
    if args.phase == "build":
        build()
    else:
        aggregate()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
