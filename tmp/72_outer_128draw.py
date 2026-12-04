#!/usr/bin/env python3
"""Outer-fold k=2 BA with 128 draws to remove 16-draw noise (deployment check).

Reuses ``canonical_gate`` and ``tmp/246_candidate_multisplit.fit_weights``.
Scores oracle outer1-4 and text-inferred k=150 groups (label-free) with 128
consecutive fresh seeds, for base12, pb115, the 18-signal full combo and the
GLM combo. Light CPU; OMP_NUM_THREADS=1.

Examples::

    >>> combos()['pb115']
    ['pb115']
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import average, fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
MIRROR = ROOT / "assets" / "inputs" / "oof_mirror"


def _ms():
    """Load the numbered multisplit helper.

    Returns:
        Module exposing ``fit_weights``.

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
    """Load a CLASSES-order signal as z-scored log-probs.

    Args:
        path: OOF matrix path.
        halley: permute HALLEY columns to CLASSES.
        probs: log-transform probabilities.

    Returns:
        (2699, 18) z-scored array.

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


def load_cands() -> dict[str, np.ndarray]:
    """Load candidate signals.

    Returns:
        Name to z-scored matrix dict.

    Examples::

        >>> 'glm' in load_cands()
        True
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


def combos() -> dict[str, list[str]]:
    """Return pre-declared combos.

    Returns:
        Label to signal names dict.

    Examples::

        >>> combos()['base12']
        []
    """
    return {
        "base12": [],
        "pb115": ["pb115"],
        "full": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
        "full_glm": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"],
    }


def inferred_groups(ctx: dict, texts: list[str], k: int = 150) -> list[np.ndarray]:
    """Build label-free prompt groups from TF-IDF word+char cosine clustering.

    Args:
        ctx: canonical context (unused except API symmetry).
        texts: train passage texts.
        k: target cluster count.

    Returns:
        List of row-index arrays (clusters).

    Examples::

        >>> len(inferred_groups(ctx, texts, k=10)) == 10
        True
    """
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts)
    c = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(texts)
    X = hstack([w, c]).tocsr()
    S = (X @ X.T).toarray()
    D = np.clip(1.0 - S, 0, 2)
    np.fill_diagonal(D, 0)
    Z = squareform(D, checks=False)
    lab = fcluster(average(Z), t=k, criterion="maxclust")
    return [np.where(lab == i)[0] for i in np.unique(lab)]


def score_outer(W: np.ndarray, ctx: dict, rows: np.ndarray, groups: list[np.ndarray],
                start: int, n: int) -> np.ndarray:
    """Score one outer fold with custom groups over n seeds.

    Args:
        W: cross-fitted weighted logits.
        ctx: canonical context.
        rows: global train rows in this outer fold.
        groups: group row-index arrays restricted to global space.
        start: first seed.
        n: number of seeds.

    Returns:
        Array of per-seed balanced accuracies.

    Examples::

        >>> score_outer(W, ctx, rows, groups, 8000, 4).shape
        (4,)
    """
    logits = np.sum(W[:, rows], axis=0)
    accs = np.zeros(n, dtype=float)
    for sd in range(start, start + n):
        rng = np.random.default_rng(sd)
        sel: list[int] = []
        for g in groups:
            idx = np.intersect1d(g, rows)
            if len(idx) >= 2:
                sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
        s = np.array(sel, dtype=int)
        loc = np.array([np.where(rows == r)[0][0] for r in s])
        accs[sd - start] = float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1)))
    return accs


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: optional args with ``--draws``, ``--k`` and ``--out``.

    Returns:
        0 on success, 2 on data error.

    Examples::

        >>> main(['--draws', '256', '--k', '150'])
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--k", type=int, default=150)
    p.add_argument("--out", type=Path, default=OUT / "outer_128draw_meta.json")
    a = p.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_cands()
    ms = _ms()
    texts = [str(t) for t in ctx["train"]["text"]]
    infer = inferred_groups(ctx, texts, k=a.k)
    report: dict[str, dict] = {}
    for label, names in combos().items():
        Z = dict(base)
        for name in names:
            Z[name] = cands[name]
        folds = {}
        for name in ("outer1", "outer2", "outer3", "outer4"):
            rows = ms.outer_rows(ctx, name)
            W = ms.fit_weights(Z, ctx, np.setdiff1d(np.arange(ctx["N"]), rows))
            oracle = score_outer(W, ctx, rows, ctx["groups"], 8000, a.draws)
            inferred = score_outer(W, ctx, rows, infer, 8000, a.draws)
            folds[name] = {
                "oracle": round(float(oracle.mean()), 6),
                "inferred": round(float(inferred.mean()), 6),
            }
        vals_o = [v["oracle"] for v in folds.values()]
        vals_i = [v["inferred"] for v in folds.values()]
        report[label] = {
            "folds": folds,
            "oracle_mean": float(np.mean(vals_o)),
            "inferred_mean": float(np.mean(vals_i)),
            "oracle_npass": int(sum(v >= 0.765 for v in vals_o)),
            "inferred_npass": int(sum(v >= 0.765 for v in vals_i)),
        }
        r = report[label]
        print(f"{label:12s} oracle={r['oracle_mean']:.6f} ({r['oracle_npass']}/4) "
              f"inferred={r['inferred_mean']:.6f} ({r['inferred_npass']}/4)", flush=True)
    tmp = a.out.with_name(f"{a.out.stem}.atomic.json")
    tmp.write_text(json.dumps({"draws": a.draws, "k": a.k, "combos": report}, indent=2) + "\n")
    tmp.replace(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
