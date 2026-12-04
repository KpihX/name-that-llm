#!/usr/bin/env python3
"""Pre-declared prediction-space sibling-collision decoder on glm_combo.

STATE §69/§76 used TF-IDF TEXT neighbors for the label-free sibling-collision
rule, which passed strict stability at T=2/weight=0.5 but failed the §82
corrected-F1 outer0-delta guard (+0.0223). This script keeps the SAME rule and
hyperparameters but builds the k=8 mutual neighbor graph from the cross-fitted
OOF PREDICTIONS (cosine similarity of probabilities) instead of passage text.
No labels enter the graph or the rule; no test data; no tuning.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('p', 'tmp/388_predspace_collision.py')  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
BAR = 0.765
T = 2.0
WEIGHT = 0.5
CUT = 0.16
K_NEIGH = 8
BLOCKS = {
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
    "canonical": list(range(0, 128)),
}
OUTERS = ("outer1", "outer2", "outer3", "outer4")


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m334', '334_new_kernel_wave_rules.py')  # doctest: +SKIP
        >>> callable(m.collision_step)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pred_links(prob: np.ndarray, ids: list[str], k: int = K_NEIGH) -> dict[str, list[tuple[int, float]]]:
    """Build MUTUAL top-k links from probability vectors (label-free).

    Args:
        prob: (N,18) probabilities for the row subset.
        ids: row id strings for the same subset.
        k: neighbor count.

    Returns:
        Dict id-string -> list of (integer row index into ``prob``, cosine sim),
        exactly the structure consumed by ``m334.collision_step``.

    Examples::

        >>> p = np.eye(3); links = pred_links(p, ['a','b','c'], 1)  # doctest: +SKIP
        >>> all(len(v) <= 1 for v in links.values())  # doctest: +SKIP
        True
    """
    X = prob / np.linalg.norm(prob, axis=1, keepdims=True)
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    order = np.argpartition(-S, k, axis=1)[:, :k]
    mutual = [set(row.tolist()) for row in order]
    links: dict[str, list[tuple[int, float]]] = {i: [] for i in ids}
    for a in range(len(ids)):
        for j in order[a]:
            if a in mutual[j] and S[a, j] >= 0.08:
                links[ids[a]].append((int(j), float(S[a, j])))
    return links


def ba(preds: np.ndarray, y: np.ndarray, samples: list[list[np.ndarray]]) -> float:
    """Mean balanced accuracy over per-fold samples.

    Args:
        preds: global predictions.
        y: labels.
        samples: fold-wise samples.

    Returns:
        Mean BA.

    Examples::

        >>> ba(np.zeros(4), np.zeros(4), [[np.arange(4)]])  # doctest: +SKIP
        1.0
    """
    return float(np.mean([
        np.mean([balanced_accuracy_score(y[s], preds[s]) for s in sf]) for sf in samples
    ]))


def main() -> None:
    """Score the prediction-space decoder and persist an atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_388", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_388", "257_pb115_inferred_groups.py")
    m334 = load_mod("m334_388", "334_new_kernel_wave_rules.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = m321.build_signal_sets()["glm_combo"]
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y = ctx["y"]
    logits = m257.crossfit_weights(Z, ctx).sum(0)
    arg = logits.argmax(1)
    prob = softmax(T * logits, axis=1)
    links = pred_links(prob, ids)
    col = m334.apply_collision(prob, arg, cg.CLASSES, links, ids, cut=CUT, weight=WEIGHT)
    o0 = ctx["m0"]
    base_o0 = float((arg[o0] == y[o0]).mean())
    delta_o0 = float((col[o0] == y[o0]).mean()) - base_o0
    fold_rows = [np.where(ctx["folds"] == f)[0] for f in range(5)]
    groups = [m321.k_groups(te, ctx, 2) for te in fold_rows]
    samples = {
        b: [[m321.sample_k(g, sd, 2) for sd in seeds] for g in groups]
        for b, seeds in BLOCKS.items()
    }
    report: dict[str, Any] = {
        "rule": "prediction-space mutual top-8 cosine neighbors, jtheyogi collision cut=0.16 weight=0.5",
        "combo": "glm_combo",
        "T": T,
        "ref": cg.REF,
        "ref_reproduced": ref,
        "flips": int((col != arg).sum()),
        "outer0_delta": delta_o0,
        "in_fold": {
            b: {"argmax": ba(arg, y, sm), "collision": ba(col, y, sm)}
            for b, sm in samples.items()
        },
        "outer": {},
    }
    inferred = m257.infer_groups(texts, 150)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        Wo = m257.crossfit_weights(Z, ctx, fit_rows)
        lo = Wo.sum(0)[rows]
        loc = [ids[i] for i in rows]
        lk = pred_links(softmax(T * lo, axis=1), loc)
        c = m334.apply_collision(
            softmax(T * lo, axis=1), lo.argmax(1), cg.CLASSES, lk, loc, cut=CUT, weight=WEIGHT
        )
        pa = np.full(ctx["N"], -1, dtype=int)
        pc = np.full(ctx["N"], -1, dtype=int)
        pa[rows], pc[rows] = lo.argmax(1), c
        e: dict[str, Any] = {}
        for b, seeds in BLOCKS.items():
            so = [m321.sample_k(m321.k_groups(rows, ctx, 2), sd, 2) for sd in seeds]
            si = [m321.sample_k(m257.groups_on_rows(inferred, rows), sd, 2) for sd in seeds]
            e[b] = {
                "oracle": {"argmax": ba(pa, y, [so]), "collision": ba(pc, y, [so])},
                "inferred": {"argmax": ba(pa, y, [si]), "collision": ba(pc, y, [si])},
            }
        report["outer"][name] = e
    for b in BLOCKS:
        vals = [report["outer"][f][b]["oracle"]["collision"] for f in OUTERS]
        report[f"outer_{b}_oracle"] = {
            "mean": float(np.mean(vals)),
            "npass_4": int(sum(v >= BAR for v in vals)),
        }
    n_in = sum(report["in_fold"][b]["collision"] >= BAR for b in BLOCKS)
    n_out = sum(report[f"outer_{b}_oracle"]["npass_4"] >= 3 for b in ("fresh8000", "fresh16000"))
    report.update({
        "in_blocks_ge_bar": n_in,
        "outer_blocks_ge3of4": n_out,
        "stable": bool(n_in == len(BLOCKS) and n_out == 2),
        "f1_delta_ok": bool(delta_o0 <= 0.01),
        "elapsed_s": round(time.time() - t0, 1),
    })
    dest = OUT / "predspace_collision_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(json.dumps({
        k: report[k]
        for k in ("flips", "outer0_delta", "in_blocks_ge_bar", "outer_blocks_ge3of4", "stable", "f1_delta_ok")
    }, indent=2), flush=True)
    print(f"DONE -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
