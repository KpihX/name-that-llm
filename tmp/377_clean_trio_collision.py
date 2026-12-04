#!/usr/bin/env python3
"""Clean trio (Qwen3Emb + PB115 + GLM) with the label-free sibling collision decoder.

STATE §81 showed the only F1-passing clean pair (PB115 + GLM) had almost no
decision signal (k=2 BA ~0.24), while §§76/77 showed the sibling-collision rule
lifts an assembled stack by +0.03 but fails F1 there. The newly trained
fold-held Qwen3Emb-0.6B OOF is a CLEAN signal with genuine standalone accuracy
(fold0 0.454, fold1 0.494, F1 outer0 near the clean reference). This script
tests the first clean stack that has both properties, using T=2 frozen from
§76's de-biased selection and ZERO fitted parameters or labels in the rule.

No tuning, no test data. Atomic meta write. Light local CPU only.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('c', 'tmp/377_clean_trio_collision.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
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
T = 2.0  # frozen from §76's unbiased pre-declared grid; no re-selection here
BAR = 0.765
K_INFERRED = 150
OUTERS = ("outer1", "outer2", "outer3", "outer4")
BLOCKS = {
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
    "canonical": list(range(0, 128)),
}


def load_mod(alias: str, rel: str):
    """Import a numbered tmp experiment module by path.

    Args:
        alias: stable alias.
        rel: path relative to the project root.

    Returns:
        Imported module object.

    Examples::

        >>> m = load_mod('m257', 'tmp/257_pb115_inferred_groups.py')  # doctest: +SKIP
        >>> callable(m.crossfit_weights)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise ImportError(rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ba_from_samples(preds: np.ndarray, y: np.ndarray, samples: list[list[np.ndarray]]) -> dict[str, Any]:
    """Mean balanced accuracy over pre-drawn fold-wise k=2 samples.

    Args:
        preds: global (2699,) predicted class ids.
        y: global (2699,) true class ids.
        samples: list of per-fold lists of row-index arrays.

    Returns:
        Dict with mean, per_fold and n_draws.

    Examples::

        >>> ba_from_samples(np.zeros(4), np.zeros(4), [[np.arange(4)]])['mean']  # doctest: +SKIP
        1.0
    """
    per_fold = [
        float(np.mean([balanced_accuracy_score(y[s], preds[s]) for s in sf])) for sf in samples
    ]
    return {
        "mean": float(np.mean(per_fold)),
        "per_fold": per_fold,
        "n_draws": sum(len(sf) for sf in samples),
    }


def main(argv: list[str] | None = None) -> None:
    """Score the clean trio under argmax and collision and persist the meta.

    Args:
        argv: optional ``--signal`` / ``--name`` / ``--out`` overrides; defaults
            reproduce the Qwen3Emb clean trio exactly.

    Examples::

        >>> main([])  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signal", type=Path, default=OUT / "qwen3emb06b_oof.npy")
    ap.add_argument("--name", default="qwen3emb")
    ap.add_argument("--out", type=Path, default=OUT / "clean_trio_collision_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    m321 = load_mod("m321_377", "tmp/321_k3_decoder_sweep.py")
    m257 = load_mod("m257_377", "tmp/257_pb115_inferred_groups.py")
    m334 = load_mod("m334_377", "tmp/334_new_kernel_wave_rules.py")

    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref}")

    qe = np.load(args.signal)
    Z = {
        args.name: cg.normz(qe),
        "pb115": cg.normz(np.load(OUT / "pb115_oof_logits.npy")),
        "glm": cg.normz(np.load(OUT / "glm_marginal_0.60_oof.npy")),
    }
    for k, v in Z.items():
        if v.shape != (ctx["N"], cg.K) or not np.isfinite(v).all():
            raise RuntimeError(f"bad signal {k}: {v.shape}")

    guard = cg.guarded_accept(qe, args.name)
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links = m334.blind_neighbors(texts, ids, k=8)
    y = ctx["y"]

    logits = m257.crossfit_weights(Z, ctx).sum(0)
    arg = logits.argmax(1)
    col = m334.apply_collision(softmax(T * logits, axis=1), arg, cg.CLASSES, links, ids)

    fold_rows = [np.where(ctx["folds"] == f)[0] for f in range(5)]
    fold_groups = [m321.k_groups(te, ctx, 2) for te in fold_rows]
    samples = {
        b: [[m321.sample_k(gs, sd, 2) for sd in seeds] for gs in fold_groups]
        for b, seeds in BLOCKS.items()
    }
    report: dict[str, Any] = {
        "protocol": "clean trio qwen3emb+pb115+glm, T=2 frozen from sec76, label-free collision, 128 draws/block",
        "ref": cg.REF,
        "ref_reproduced": ref,
        "guard_qwen3emb": guard,
        "T": T,
        "flips": int((col != arg).sum()),
        "in_fold": {},
        "outer": {},
    }
    for b, sm in samples.items():
        a = ba_from_samples(arg, y, sm)
        c = ba_from_samples(col, y, sm)
        report["in_fold"][b] = {"argmax": a["mean"], "collision": c["mean"], "delta": c["mean"] - a["mean"]}
        print(f"in-fold {b:11s} arg {a['mean']:.6f} -> col {c['mean']:.6f} ({c['mean']-a['mean']:+.6f})", flush=True)

    groups_inferred = m257.infer_groups(texts, K_INFERRED)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        loc = [ids[i] for i in rows]
        lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
        lo = m257.crossfit_weights(Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)).sum(0)[rows]
        _, co = m334.preds_with_rule(T * lo, rows, ctx, lk, loc, "collision")
        pa = np.full(ctx["N"], -1, dtype=int)
        pc = np.full(ctx["N"], -1, dtype=int)
        pa[rows], pc[rows] = lo.argmax(1), co
        entry: dict[str, Any] = {}
        for b, seeds in BLOCKS.items():
            so = [m321.sample_k(m321.k_groups(rows, ctx, 2), sd, 2) for sd in seeds]
            si = [m321.sample_k(m257.groups_on_rows(groups_inferred, rows), sd, 2) for sd in seeds]
            entry[b] = {
                "oracle": {"argmax": ba_from_samples(pa, y, [so])["mean"], "collision": ba_from_samples(pc, y, [so])["mean"]},
                "inferred": {"argmax": ba_from_samples(pa, y, [si])["mean"], "collision": ba_from_samples(pc, y, [si])["mean"]},
            }
        report["outer"][name] = entry
        print(f"outer {name:7s} " + " ".join(
            f"{b}: O {entry[b]['oracle']['argmax']:.4f}->{entry[b]['oracle']['collision']:.4f}"
            for b in BLOCKS), flush=True)

    in_ok = sum(v["collision"] >= BAR for v in report["in_fold"].values())
    outer_ok = {
        b: sum(report["outer"][f][b]["oracle"]["collision"] >= BAR for f in OUTERS) for b in BLOCKS
    }
    report["verdict"] = {
        "F1_pass": bool(guard["F1"]),
        "in_fold_blocks_ge_bar": in_ok,
        "outer_oracle_ge_bar": outer_ok,
        "stable_bar_pass": bool(in_ok == len(BLOCKS) and all(v >= 3 for v in outer_ok.values())),
    }
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = args.out
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"VERDICT {report['verdict']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
