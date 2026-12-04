#!/usr/bin/env python3
"""Pre-declared de-biasing of the jtheyogi collision decoder's temperature T.

The §69 winner (``glm_combo`` at T=2) had T read off the EVALUATION blocks from
the fixed grid {1,2,4,8} — a selection-bias caveat. This script removes it:

  * SELECTION blocks: 24000-24127 and 32000-32127 ONLY (128 draws each).
  * Candidates: combos {base12, pb115, glm_combo} x T {1,2,4,8} (12 cells).
  * Criterion: best MEAN 128-draw in-fold collision BA over the two selection
    blocks. The chosen (combo, T) is frozen BEFORE touching any held-out block.
  * HELD-OUT evaluation of the chosen cell ONLY: fresh8000-8127,
    fresh16000-16127, canonical 0-127 (128 draws each), plus prompt-disjoint
    outer1-4 under ORACLE groups and label-free text-INFERRED k=150 groups
    (128 draws each, ensemble weights fit outside each outer fold).

The rule itself is the verbatim label-free sibling-collision decoder of
tmp/334 (jtheyogi exp28/29 cell 36; cut=0.16, weight=0.5, k=8); T only rescales
z-scored OOF logits to the calibrated-posterior scale the pulled notebooks
assume. No label-dependent fit, no outer0 tuning, no weight/seed selection on
any held-out block. Light local CPU only (OMP_NUM_THREADS=1); no xssh/GPU/
download/test data; no push/submit; no ledger or nbs change.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/340_collision_unbiased.py \
      --out assets/outputs/collision_unbiased_meta.json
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
BAR = 0.765
COMBOS = ("base12", "pb115", "glm_combo")
TEMPS = (1.0, 2.0, 4.0, 8.0)
SELECTION_BLOCKS = {
    "fresh24000": list(range(24000, 24128)),
    "fresh32000": list(range(32000, 32128)),
}
EVAL_BLOCKS = {
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
    "canonical": list(range(0, 128)),
}
OUTERS = ("outer1", "outer2", "outer3", "outer4")
K_INFERRED = 150


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m321 = _load("k3_340", "tmp/321_k3_decoder_sweep.py")
m257 = _load("inf_340", "tmp/257_pb115_inferred_groups.py")
m334 = _load("wave_340", "tmp/334_new_kernel_wave_rules.py")


def sample_matrix(groups_by_fold: list[list[np.ndarray]], seeds: list[int]) -> list[list[np.ndarray]]:
    """Pre-draw k=2 row samples per (fold, seed); identical to m321.sample_k."""
    return [[m321.sample_k(gs, sd, 2) for sd in seeds] for gs in groups_by_fold]


def ba_from_samples(preds: np.ndarray, y: np.ndarray, samples: list[list[np.ndarray]]) -> dict[str, Any]:
    """Mean BA over folds and seeds using pre-drawn samples (no re-seeding)."""
    per_fold = [
        float(np.mean([balanced_accuracy_score(y[s], preds[s]) for s in sf])) for sf in samples
    ]
    return {"mean": float(np.mean(per_fold)), "per_fold": per_fold, "n_draws": sum(len(sf) for sf in samples)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "collision_unbiased_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    assert abs(ref - cg.REF) < 1e-9, f"REF drift: {ref} != {cg.REF}"
    print(f"REF reproduced: {ref:.16f}", flush=True)

    sets = m321.build_signal_sets()
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links_full = m334.blind_neighbors(texts, ids, k=8)
    y = ctx["y"]

    # Fold-wise pre-drawn samples shared by every (combo,T) candidate.
    fold_rows = [np.where(ctx["folds"] == f)[0] for f in range(5)]
    fold_groups = [m321.k_groups(te, ctx, 2) for te in fold_rows]
    sel_samples = {b: sample_matrix(fold_groups, seeds) for b, seeds in SELECTION_BLOCKS.items()}
    eval_samples = {b: sample_matrix(fold_groups, seeds) for b, seeds in EVAL_BLOCKS.items()}

    # One logit/argmax/prediction vector per (combo,T). T is a fixed scalar;
    # no parameter is fit on any evaluation block.
    preds: dict[tuple[str, float], np.ndarray] = {}
    argmax: dict[str, np.ndarray] = {}
    flips: dict[tuple[str, float], int] = {}
    for combo in COMBOS:
        Z = sets[combo]
        logits = m257.crossfit_weights(Z, ctx).sum(0)
        arg = logits.argmax(1)
        argmax[combo] = arg
        for T in TEMPS:
            prob = softmax(T * logits, axis=1)
            col = m334.apply_collision(prob, arg, cg.CLASSES, links_full, ids)
            preds[(combo, T)] = col
            flips[(combo, T)] = int((col != arg).sum())
        print(f"{combo:10s} logits ready; flips " + " ".join(
            f"T{T:g}:{flips[(combo, T)]}" for T in TEMPS), flush=True)

    # ---- STEP 1: select (combo,T) on 24000+32000 ONLY ------------------------
    selection: dict[str, Any] = {
        "blocks": {b: [s[0], s[-1]] for b, s in SELECTION_BLOCKS.items()},
        "n_draws_per_block": 128,
        "combos": list(COMBOS),
        "temperatures": list(TEMPS),
        "criterion": "max mean of the two selection-block 128-draw in-fold collision BA",
        "cells": {},
    }
    best: tuple[str, float] | None = None
    best_mean = -1.0
    for combo in COMBOS:
        for T in TEMPS:
            per_block = {
                b: ba_from_samples(preds[(combo, T)], y, sel_samples[b])["mean"]
                for b in SELECTION_BLOCKS
            }
            mean = float(np.mean(list(per_block.values())))
            selection["cells"][f"{combo}|T{T:g}"] = {
                "mean": mean, "per_block": per_block, "n_flipped": flips[(combo, T)],
            }
            if mean > best_mean:
                best_mean, best = mean, (combo, T)
            print(f"select {combo:10s} T={T:<4g} 24000={per_block['fresh24000']:.6f} "
                  f"32000={per_block['fresh32000']:.6f} mean={mean:.6f}", flush=True)
    if best is None:
        raise RuntimeError("no selection candidate")
    combo, T = best
    print(f"CHOSEN (frozen before held-out evaluation): {combo} T={T:g} mean={best_mean:.6f}", flush=True)

    # ---- STEP 2: held-out evaluation of the CHOSEN cell ONLY -----------------
    chosen_pred = preds[(combo, T)]
    held: dict[str, Any] = {"chosen": {"combo": combo, "T": T, "selection_mean": best_mean},
                            "in_fold": {}, "outer": {}}
    for b, samples in eval_samples.items():
        a = ba_from_samples(argmax[combo], y, samples)
        c = ba_from_samples(chosen_pred, y, samples)
        held["in_fold"][b] = {"argmax": a["mean"], "collision": c["mean"],
                              "delta": c["mean"] - a["mean"], "per_fold": c["per_fold"],
                              "n_draws": c["n_draws"]}
        print(f"held in-fold {b:10s} arg={a['mean']:.6f} col={c['mean']:.6f} "
              f"delta={c['mean']-a['mean']:+.6f}", flush=True)

    groups_inferred = m257.infer_groups(texts, K_INFERRED)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        loc = [ids[i] for i in rows]
        lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
        lo = m257.crossfit_weights(
            sets[combo], ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)
        ).sum(0)[rows]
        _, co = m334.preds_with_rule(T * lo, rows, ctx, lk, loc, "collision")
        pa = np.full(ctx["N"], -1, dtype=int)
        pc = np.full(ctx["N"], -1, dtype=int)
        pa[rows], pc[rows] = lo.argmax(1), co
        # Per-block k=2 samples under ORACLE prompt groups and label-free
        # INFERRED k=150 groups (no prompt_id on the real test).
        entry: dict[str, Any] = {}
        for b in EVAL_BLOCKS:
            # Each block uses its OWN 128 seeds; re-draw samples per block.
            so = [m321.sample_k(m321.k_groups(rows, ctx, 2), sd, 2) for sd in EVAL_BLOCKS[b]]
            si = [m321.sample_k(m257.groups_on_rows(groups_inferred, rows), sd, 2)
                  for sd in EVAL_BLOCKS[b]]
            entry[b] = {
                "oracle": {"argmax": ba_from_samples(pa, y, [so])["mean"],
                           "collision": ba_from_samples(pc, y, [so])["mean"]},
                "inferred": {"argmax": ba_from_samples(pa, y, [si])["mean"],
                             "collision": ba_from_samples(pc, y, [si])["mean"]},
            }
        held["outer"][name] = entry
        print(f"held outer {name:7s} " + " ".join(
            f"{b}:O {entry[b]['oracle']['argmax']:.4f}->{entry[b]['oracle']['collision']:.4f} "
            f"I {entry[b]['inferred']['argmax']:.4f}->{entry[b]['inferred']['collision']:.4f}"
            for b in EVAL_BLOCKS), flush=True)

    # ---- Verdict: did >=0.765 survive an unbiased T? -------------------------
    in_fold_ge = {b: v["collision"] >= BAR for b, v in held["in_fold"].items()}
    outer_ge = {
        mode: {b: sum(e[b][mode]["collision"] >= BAR for e in held["outer"].values())
               for b in EVAL_BLOCKS}
        for mode in ("oracle", "inferred")
    }
    verdict = {
        "bar": BAR,
        "in_fold_held_blocks_ge_bar": in_fold_ge,
        "n_infold_held_ge_bar": sum(in_fold_ge.values()),
        "outer_folds_ge_bar": outer_ge,
        "survives_unbiased_T": bool(
            all(in_fold_ge.values()) and all(v == len(OUTERS) for v in outer_ge["oracle"].values())
        ),
    }
    report: dict[str, Any] = {
        "rule": "jtheyogi exp28/29 cell 36 sibling collision (verbatim tmp/334; cut=0.16, weight=0.5, k=8)",
        "purpose": "remove T-selection bias: choose (combo,T) on 24000+32000 ONLY, evaluate on held-out blocks",
        "ref": cg.REF,
        "ref_reproduced": ref,
        "selection": selection,
        "chosen": {"combo": combo, "T": T, "selection_mean": best_mean,
                   "n_flipped_infold": flips[(combo, T)]},
        "held_out": held,
        "verdict": verdict,
        "leakage_controls": [
            "T selected only on selection blocks 24000/32000; 8000/16000/canonical/outer never used for selection",
            "ensemble weights are the exact cross-fitted canonical_gate fit (TS pinned 0.45); outer weights fit without the outer fold's labels",
            "collision graph is text-only mutual TF-IDF neighbors; zero labels in the rule",
            "no outer0 tuning, no weight/seed search on any held-out block, no test data",
        ],
        "compute": "light local CPU only (OMP_NUM_THREADS=1); no xssh/GPU/download; no push/submit; no ledger/nbs change",
        "elapsed_s": float(time.time() - t0),
    }
    t = args.out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.out)
    print(f"meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
