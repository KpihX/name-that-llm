#!/usr/bin/env python3
"""Large-draw seed CI for the best verified k=2 combinations.

Reuses ``canonical_gate`` helpers and ``tmp/246_candidate_multisplit.fit_weights``;
fits weights once with cross-fitting, then scores 320 independent k=2 seed draws
per combo to quantify how much of a single 16-draw gate estimate is seed noise.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/259_seed_ci.py --seeds 320

Examples (API)::

    >>> combos()['glm_pb115'][:3]
    ['glm', 'pb115']
    >>> score_draws(W, ctx, 0, 8)[0] >= 0.0
    True
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
MIRROR = ROOT / "assets" / "inputs" / "oof_mirror"


def _ms():
    """Load the numbered multisplit helper module.

    Returns:
        The imported ``tmp/246_candidate_multisplit.py`` module.

    Examples::

        >>> hasattr(_ms(), 'fit_weights')
        True
        >>> callable(_ms().outer_rows)
        True
    """
    spec = importlib.util.spec_from_file_location(
        "ms", ROOT / "tmp" / "246_candidate_multisplit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ms"] = mod
    spec.loader.exec_module(mod)
    return mod


def combos() -> dict[str, list[str]]:
    """Return pre-declared combos drawn from verified §§39/45/50 results.

    Returns:
        Dict of readable label to signal-name list; no tuning is performed.

    Examples::

        >>> combos()['glm_full'][0]
        'glm'
        >>> 'pb115' in combos()['alt_full']
        True
    """
    return {
        "base12": [],
        "pb115": ["pb115"],
        "glm_pb115": ["glm", "pb115"],
        "alt_full": ["pb115", "lo", "lg", "e2", "p2x_g1", "hgb_l15", "famspec"],
        "glm_full": ["glm", "pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
    }


def load_signals() -> dict[str, np.ndarray]:
    """Load all z-scored candidate signals used by the pre-declared combos.

    Returns:
        Dict of short name to z-scored ``(2699, 18)`` matrix.

    Examples::

        >>> s = load_signals()
        >>> 'glm' in s and 'hgb_l15' in s
        True
        >>> all(v.shape == (2699, 18) for v in s.values())
        True
    """

    def z(path: Path, halley: bool = False, probs: bool = False) -> np.ndarray:
        a = np.asarray(np.load(path), dtype=float)
        if probs:
            a = np.log(np.clip(a, 1e-12, 1))
        if halley:
            a = a[:, [cg.HALLEY.index(c) for c in cg.CLASSES]]
        return cg.normz(a)

    return {
        "pb115": z(OUT / "pb115_oof_logits.npy"),
        "q8n_plain": z(OUT / "q8n_plain_oof.npy"),
        "glm": z(OUT / "glm_marginal_0.60_oof.npy"),
        "e2": z(OUT / "lora14b_e2_centered_group_oof.npy", halley=True, probs=True),
        "lo": z(MIRROR / "assets__inputs__llama8b_centered_loo_oof.npy", halley=True, probs=True),
        "lg": z(MIRROR / "assets__inputs__llama8b_centered_group_oof.npy", halley=True, probs=True),
        "p2x_g1": z(OUT / "lora14b_p2x_g1_centered_group_oof.npy", halley=True, probs=True),
        "hgb_l15": z(OUT / "hgb_l15_oof.npy"),
        "famspec": z(OUT / "famspec_oof.npy"),
    }


def score_draws(W: np.ndarray, ctx: dict, start: int, count: int) -> np.ndarray:
    """Score k=2 balanced accuracy for ``count`` consecutive seeds.

    Args:
        W: cross-fitted weighted logits of shape ``(n_signals, N, 18)``.
        ctx: canonical context holding prompt groups and integer labels.
        start: first RNG seed (inclusive).
        count: number of consecutive seeds to evaluate.

    Returns:
        Float array of length ``count`` with one mean-over-folds BA per seed.

    Examples::

        >>> a = score_draws(W, ctx, 0, 4)
        >>> a.shape
        (4,)
        >>> bool(((a >= 0) & (a <= 1)).all())
        True
    """
    accs = np.zeros((5, count), dtype=float)
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        logits = np.sum(W[:, te], axis=0)
        grp = cg.k2_groups(te, ctx)
        for sd in range(start, start + count):
            s = cg.sample(grp, sd)
            loc = np.array([np.where(te == r)[0][0] for r in s])
            accs[f, sd - start] = float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1)))
    return accs.mean(axis=0)


def main(argv: list[str] | None = None) -> int:
    """CLI: compute per-combo seed CIs and write an atomic JSON report.

    Args:
        argv: optional args with ``--seeds`` and ``--out``.

    Returns:
        0 on success, 2 on a data error.

    Examples::

        >>> main(['--seeds', '32', '--out', '/tmp/ci.json'])
        0
        >>> main(['--help'])
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=320)
    p.add_argument("--out", type=Path, default=OUT / "seed_ci_meta.json")
    args = p.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_signals()
    ms = _ms()
    report: dict[str, dict] = {}
    for label, names in combos().items():
        Z = dict(base)
        for name in names:
            Z[name] = cands[name]
        W = np.zeros((len(Z), ctx["N"], cg.K), dtype=float)
        for f in range(5):
            fit_rows = np.where(ctx["folds"] != f)[0]
            W += ms.fit_weights(Z, ctx, fit_rows)
        a = score_draws(W, ctx, 0, args.seeds)
        report[label] = {
            "signals": names,
            "mean": float(a.mean()),
            "std": float(a.std()),
            "ci_lo": float(np.quantile(a, 0.025)),
            "ci_hi": float(np.quantile(a, 0.975)),
            "min": float(a.min()),
        }
        print(
            f"{label:12s} mean={a.mean():.6f} CI95=[{report[label]['ci_lo']:.6f},"
            f"{report[label]['ci_hi']:.6f}] min={a.min():.6f}",
            flush=True,
        )
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
