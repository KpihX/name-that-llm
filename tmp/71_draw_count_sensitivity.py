#!/usr/bin/env python3
"""Test whether canonical-vs-fresh gate gaps are 16-draw sampling noise.

Uses the exact cross-fitted weights from ``tmp/246_candidate_multisplit.fit_weights``
but evaluates N draws per seed block instead of the canonical 16. If the
canonical 0-15 advantage collapses toward the fresh blocks as N grows, the
"seed artifact" verdict is a draw-count effect; if it persists, the ceiling
stands. Light CPU; OMP_NUM_THREADS=1.

Examples::

    >>> combos()['base12']
    []
    >>> score_block(W, ctx, 0, 4).shape
    (4,)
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
    """Load the numbered multisplit helper.

    Returns:
        The loaded module exposing ``fit_weights``.

    Examples::

        >>> callable(_ms().fit_weights)
        True
    """
    spec = importlib.util.spec_from_file_location("ms", ROOT / "tmp" / "246_candidate_multisplit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ms"] = mod
    spec.loader.exec_module(mod)
    return mod


def _z(path: Path, halley: bool = False, probs: bool = False) -> np.ndarray:
    """Load a signal as z-scored CLASSES-order log-probs.

    Args:
        path: OOF matrix path.
        halley: permute HALLEY columns to CLASSES.
        probs: log-transform probabilities.

    Returns:
        Z-scored (2699, 18) matrix.

    Examples::

        >>> _z(OUT / 'pb115_oof_logits.npy').shape
        (2699, 18)
    """
    a = np.asarray(np.load(path), dtype=float)
    if probs:
        a = np.log(np.clip(a, 1e-12, 1))
    if halley:
        a = a[:, [cg.HALLEY.index(c) for c in cg.CLASSES]]
    return cg.normz(a)


def combos() -> dict[str, list[str]]:
    """Return pre-declared combo labels to signal names.

    Returns:
        Dict of label to list of candidate names.

    Examples::

        >>> combos()['pb115']
        ['pb115']
    """
    return {
        "base12": [],
        "pb115": ["pb115"],
        "full": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
        "full_glm": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"],
    }


def load_cands() -> dict[str, np.ndarray]:
    """Load candidate signals used by the combos.

    Returns:
        Dict of short name to z-scored matrix.

    Examples::

        >>> sorted(load_cands())[:2]
        ['e2', 'glm']
    """
    return {
        "pb115": _z(OUT / "pb115_oof_logits.npy"),
        "q8n_plain": _z(OUT / "q8n_plain_oof.npy"),
        "glm": _z(OUT / "glm_marginal_0.60_oof.npy"),
        "e2": _z(OUT / "lora14b_e2_centered_group_oof.npy", halley=True, probs=True),
        "lo": _z(MIRROR / "assets__inputs__llama8b_centered_loo_oof.npy", halley=True, probs=True),
        "lg": _z(MIRROR / "assets__inputs__llama8b_centered_group_oof.npy", halley=True, probs=True),
        "p2x_g1": _z(OUT / "lora14b_p2x_g1_centered_group_oof.npy", halley=True, probs=True),
    }


def score_block(W: np.ndarray, ctx: dict, start: int, n: int) -> np.ndarray:
    """Score ``n`` consecutive seeds averaged over folds.

    Args:
        W: cross-fitted weighted logits (n_signals, N, 18).
        ctx: canonical context.
        start: first seed.
        n: number of consecutive seeds.

    Returns:
        Array of length ``n`` with fold-averaged BA per seed.

    Examples::

        >>> a = score_block(W, ctx, 0, 3)
        >>> a.shape
        (3,)
    """
    accs = np.zeros((5, n), dtype=float)
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        logits = np.sum(W[:, te], axis=0)
        grp = cg.k2_groups(te, ctx)
        for sd in range(start, start + n):
            s = cg.sample(grp, sd)
            loc = np.array([np.where(te == r)[0][0] for r in s])
            accs[f, sd - start] = float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1)))
    return accs.mean(axis=0)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: optional args with ``--draws`` and ``--out``.

    Returns:
        0 on success, 2 on data error.

    Examples::

        >>> main(['--draws', '32', '--out', '/tmp/draw.json'])
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--out", type=Path, default=OUT / "draw_count_sensitivity_meta.json")
    a = p.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_cands()
    ms = _ms()
    report: dict[str, dict] = {}
    for label, names in combos().items():
        Z = dict(base)
        for name in names:
            Z[name] = cands[name]
        W = np.zeros((len(Z), ctx["N"], cg.K), dtype=float)
        for f in range(5):
            W += ms.fit_weights(Z, ctx, np.where(ctx["folds"] != f)[0])
        blocks = {}
        for name, start in (("canon_0", 0), ("fresh_8000", 8000), ("fresh_16000", 16000)):
            vals = score_block(W, ctx, start, a.draws)
            blocks[name] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "sem": float(vals.std() / np.sqrt(a.draws)),
            }
        report[label] = blocks
        gap = blocks["canon_0"]["mean"] - blocks["fresh_8000"]["mean"]
        print(f"{label:12s} canon={blocks['canon_0']['mean']:.6f} "
              f"fresh8k={blocks['fresh_8000']['mean']:.6f} gap={gap:+.6f} "
              f"sem≈{blocks['canon_0']['sem']:.4f}", flush=True)
    tmp = a.out.with_name(f"{a.out.stem}.atomic.json")
    tmp.write_text(json.dumps({"draws": a.draws, "blocks": report}, indent=2) + "\n")
    tmp.replace(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
