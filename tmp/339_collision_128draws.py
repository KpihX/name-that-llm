#!/usr/bin/env python3
"""128-draw robustness of the winning glm_combo/T2 collision cell (§§73-74).

Pre-declared: same rule/combo/T as tmp/336-337, seed blocks canonical 0-127,
FRESH 8000-8127 and 16000-16127; in-fold five utkarsh folds and prompt-disjoint
outer1-4 on both FRESH blocks, weights fit outside each outer fold. Plain argmax
control is computed on the exact same draws. Light local CPU only.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/339_collision_128draws.py \
      --out assets/outputs/new_kernel_wave_collision_128draws_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
BLOCKS = {
    "canonical": list(range(128)),
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
}
OUTERS = ("outer1", "outer2", "outer3", "outer4")
T = 2.0
BAR = 0.765


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m321 = _load("k3_339", "tmp/321_k3_decoder_sweep.py")
m257 = _load("inf_339", "tmp/257_pb115_inferred_groups.py")
m334 = _load("wave_339", "tmp/334_new_kernel_wave_rules.py")


def score(preds: np.ndarray, rows: np.ndarray, ctx: dict, seeds: list[int]) -> dict[str, float]:
    te = np.sort(rows)
    gs = m321.k_groups(te, ctx, 2)
    accs = []
    for sd in seeds:
        s = m321.sample_k(gs, sd, 2)
        accs.append(float(balanced_accuracy_score(ctx["y"][s], preds[s])))
    return {"mean": float(np.mean(accs)), "std": float(np.std(accs))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "new_kernel_wave_collision_128draws_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    Z = m321.build_signal_sets()["glm_combo"]
    W = m257.crossfit_weights(Z, ctx)
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    logits = W.sum(0)
    arg = logits.argmax(1)
    col = m334.apply_collision(
        softmax(T * logits, axis=1), arg, cg.CLASSES,
        m334.blind_neighbors(texts, ids, k=8), ids,
    )
    report: dict[str, Any] = {"combo": "glm_combo", "T": T, "n_draws": 128,
                              "bar": BAR, "in_fold": {}, "outer": {}}
    for b, seeds in BLOCKS.items():
        per: dict[str, dict[str, float]] = {}
        for f in range(5):
            te = np.where(ctx["folds"] == f)[0]
            per[str(f)] = {"argmax": score(arg, te, ctx, seeds)["mean"],
                           "collision": score(col, te, ctx, seeds)["mean"]}
        report["in_fold"][b] = {
            "argmax": float(np.mean([v["argmax"] for v in per.values()])),
            "collision": float(np.mean([v["collision"] for v in per.values()])),
            "per_fold": per,
        }
        print(f"in-fold {b:10s} arg={report['in_fold'][b]['argmax']:.6f} "
              f"col={report['in_fold'][b]['collision']:.6f} "
              f"delta={report['in_fold'][b]['collision']-report['in_fold'][b]['argmax']:+.6f}", flush=True)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        loc = [ids[i] for i in rows]
        lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
        entry: dict[str, Any] = {}
        for b, seeds in BLOCKS.items():
            lo = m257.crossfit_weights(
                Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)
            ).sum(0)[rows]
            _, co = m334.preds_with_rule(T * lo, rows, ctx, lk, loc, "collision")
            pa = np.full(ctx["N"], -1, dtype=int)
            pc = np.full(ctx["N"], -1, dtype=int)
            pa[rows], pc[rows] = lo.argmax(1), co
            entry[b] = {"argmax": score(pa, rows, ctx, seeds)["mean"],
                        "collision": score(pc, rows, ctx, seeds)["mean"]}
        report["outer"][name] = entry
        print(f"outer {name:8s} " + " ".join(
            f"{b}:{v['argmax']:.4f}->{v['collision']:.4f}" for b, v in entry.items()), flush=True)
    report["n_infold_blocks_ge_bar"] = int(sum(
        v["collision"] >= BAR for v in report["in_fold"].values()))
    report["outer_nfolds_ge_bar"] = {
        b: int(sum(v[b]["collision"] >= BAR for v in report["outer"].values())) for b in BLOCKS
    }
    report["elapsed_s"] = float(time.time() - t0)
    t = args.out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.out)
    print(f"meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
