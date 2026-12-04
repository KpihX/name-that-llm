#!/usr/bin/env python3
"""Label-free fixed-temperature sensitivity of the jtheyogi collision decoder.

The pulled notebooks feed ``collision_step`` CALIBRATED posteriors (the
``prob`` of the apex pipeline). Our verified OOF ensemble logits are z-scored
signal sums whose scale is arbitrary; at T=1 the rule therefore makes zero
in-fold flips (tmp/334). This sweep rescales the logits by fixed scalars only
(no fitted parameter, no label, no outer0 tuning) to test whether the rule is
genuinely inert or merely scale-mismatched.

Protocol identical to tmp/334: k=2 fold-wise, canonical 0-15 + FRESH 8000/16000
in-fold, prompt-disjoint outer1-4 with weights fit outside the fold, fresh 8000.
Light local CPU only; no xssh/GPU/download/test data.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/335_collision_temp_sweep.py \
      --out assets/outputs/new_kernel_wave_collision_temp_meta.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
CANON = list(range(16))
FRESH8 = list(range(8000, 8016))
FRESH16 = list(range(16000, 16016))
TEMPS = (1.0, 2.0, 4.0, 8.0)


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m321 = _load("k3_335", "tmp/321_k3_decoder_sweep.py")
m257 = _load("inf_335", "tmp/257_pb115_inferred_groups.py")
m334 = _load("wave_335", "tmp/334_new_kernel_wave_rules.py")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "new_kernel_wave_collision_temp_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    sets = m321.build_signal_sets()
    for label, expected in m321.EXPECTED_CANON.items():
        m = m321.score_in_fold_k(
            m257.crossfit_weights(sets[label], ctx), ctx, 2, CANON, "argmax"
        )["mean"]
        assert abs(m - expected) < 1e-8, f"{label} reference drift"
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links_full = m334.blind_neighbors(texts, ids, k=8)
    report: dict[str, Any] = {
        "rule": "jtheyogi exp28/29 cell 36 sibling collision",
        "temperatures": list(TEMPS),
        "note": "fixed scalars only; no fitted calibration, no label, no outer0 tuning",
        "cells": {},
    }
    for label in ("base12", "pb115", "sect45_full", "glm_combo"):
        Z = sets[label]
        logits = m257.crossfit_weights(Z, ctx).sum(0)
        arg = logits.argmax(1)
        # Precompute per-outer-fold weights and restricted neighbor graphs once.
        outer_pre: dict[str, tuple[np.ndarray, np.ndarray, Any, list[str]]] = {}
        for name in ("outer1", "outer2", "outer3", "outer4"):
            rows = m257.outer_rows(ctx, name)
            lo = m257.crossfit_weights(
                Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)
            ).sum(0)[rows]
            loc = [ids[i] for i in rows]
            outer_pre[name] = (rows, lo, m334.blind_neighbors([texts[i] for i in rows], loc, 8), loc)
        perT: dict[str, Any] = {}
        for T in TEMPS:
            prob = softmax(T * logits, axis=1)
            col = m334.apply_collision(prob, arg, cg.CLASSES, links_full, ids)
            entry: dict[str, Any] = {"n_flipped_infold": int((col != arg).sum())}
            for bname, seeds in (("canonical", CANON), ("fresh8000", FRESH8), ("fresh16000", FRESH16)):
                fold: dict[str, dict[str, float]] = {}
                for f in range(5):
                    te = np.where(ctx["folds"] == f)[0]
                    fold[str(f)] = {
                        "argmax": m334.k2_score_preds(arg, te, ctx, seeds)["mean"],
                        "collision": m334.k2_score_preds(col, te, ctx, seeds)["mean"],
                    }
                entry[bname] = {
                    "argmax": float(np.mean([v["argmax"] for v in fold.values()])),
                    "collision": float(np.mean([v["collision"] for v in fold.values()])),
                }
            oe: dict[str, dict[str, Any]] = {}
            for name, (rows, lo, lk, loc) in outer_pre.items():
                ag, co = m334.preds_with_rule(T * lo, rows, ctx, lk, loc, "collision")
                pa = np.full(ctx["N"], -1, dtype=int)
                pc = np.full(ctx["N"], -1, dtype=int)
                pa[rows], pc[rows] = ag, co
                oe[name] = {
                    "n_flipped": int((ag != co).sum()),
                    "argmax": m334.k2_score_preds(pa, rows, ctx, FRESH8)["mean"],
                    "collision": m334.k2_score_preds(pc, rows, ctx, FRESH8)["mean"],
                }
            entry["outer_fresh8000"] = {
                "argmax": float(np.mean([v["argmax"] for v in oe.values()])),
                "collision": float(np.mean([v["collision"] for v in oe.values()])),
                "n_flipped": int(sum(v["n_flipped"] for v in oe.values())),
                "per_fold": oe,
            }
            perT[f"T{T:g}"] = entry
            print(
                f"{label:12s} T={T:<4g} flips_in={entry['n_flipped_infold']:4d} "
                f"canon {entry['canonical']['collision']-entry['canonical']['argmax']:+.6f} "
                f"f8 {entry['fresh8000']['collision']-entry['fresh8000']['argmax']:+.6f} "
                f"f16 {entry['fresh16000']['collision']-entry['fresh16000']['argmax']:+.6f} "
                f"outer {entry['outer_fresh8000']['collision']-entry['outer_fresh8000']['argmax']:+.6f}",
                flush=True,
            )
        report["cells"][label] = perT
    report["elapsed_s"] = float(time.time() - t0)
    t = args.out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.out)
    print(f"meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
