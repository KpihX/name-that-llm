#!/usr/bin/env python3
"""Decisive stability check of the jtheyogi collision decoder on verified logits.

Pre-declared before scoring (reusing the already pre-declared T grid of tmp/335):
  * combos = sect45_full, glm_combo (the two strongest §45/§50 templates)
  * T in {1,2,4}; plain argmax control is identical at every T
  * in-fold seed blocks = canonical 0-15 + FRESH 8000/16000/24000/32000
  * prompt-disjoint outer1-4 on TWO untouched blocks (FRESH 8000, 16000),
    weights fit outside each evaluated fold
  * pass rule (§62/§65): in-fold mean >=0.765 on >=4/5 blocks AND >=3/4 outer
    folds >=0.765 on >=2 FRESH blocks.

Light local CPU only; no xssh/GPU/download/test data, no outer0 tuning.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/336_collision_decisive.py \
      --out assets/outputs/new_kernel_wave_collision_decisive_meta.json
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
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
    "fresh32000": list(range(32000, 32016)),
}
OUTER_BLOCKS = ("fresh8000", "fresh16000")
OUTERS = ("outer1", "outer2", "outer3", "outer4")
TEMPS = (1.0, 2.0, 4.0)
COMBOS = ("sect45_full", "glm_combo")
BAR = 0.765


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m321 = _load("k3_336", "tmp/321_k3_decoder_sweep.py")
m257 = _load("inf_336", "tmp/257_pb115_inferred_groups.py")
m334 = _load("wave_336", "tmp/334_new_kernel_wave_rules.py")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "new_kernel_wave_collision_decisive_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    sets = m321.build_signal_sets()
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links_full = m334.blind_neighbors(texts, ids, k=8)
    report: dict[str, Any] = {
        "rule": "jtheyogi exp28/29 cell 36 sibling collision (verbatim)",
        "bar": BAR,
        "temperatures": list(TEMPS),
        "blocks": {k: [v[0], v[-1]] for k, v in BLOCKS.items()},
        "outer_blocks": list(OUTER_BLOCKS),
        "pass_rule": "in-fold >=0.765 on >=4/5 blocks AND >=3/4 outer folds >=0.765 on >=2 FRESH blocks",
        "cells": {},
    }
    for label in COMBOS:
        Z = sets[label]
        logits = m257.crossfit_weights(Z, ctx).sum(0)
        arg = logits.argmax(1)
        infold_flag = {
            b: m321.score_in_fold_k(
                m257.crossfit_weights(Z, ctx), ctx, 2, sd, "argmax"
            )["mean"]
            for b, sd in BLOCKS.items()
        }
        outer_pre: dict[str, tuple[np.ndarray, Any, list[str], np.ndarray]] = {}
        for name in OUTERS:
            rows = m257.outer_rows(ctx, name)
            loc = [ids[i] for i in rows]
            lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
            los = {
                b: m257.crossfit_weights(
                    Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)
                ).sum(0)[rows]
                for b in OUTER_BLOCKS
            }
            outer_pre[name] = (rows, lk, loc, los)
        perT: dict[str, Any] = {}
        for T in TEMPS:
            col = m334.apply_collision(softmax(T * logits, axis=1), arg, cg.CLASSES, links_full, ids)
            infold: dict[str, float] = {}
            for b, sd in BLOCKS.items():
                accs = [
                    m334.k2_score_preds(col, np.where(ctx["folds"] == f)[0], ctx, sd)["mean"]
                    for f in range(5)
                ]
                infold[b] = float(np.mean(accs))
            outer: dict[str, dict[str, float]] = {}
            for name, (rows, lk, loc, los) in outer_pre.items():
                outer[name] = {}
                for b in OUTER_BLOCKS:
                    _, co = m334.preds_with_rule(T * los[b], rows, ctx, lk, loc, "collision")
                    pc = np.full(ctx["N"], -1, dtype=int)
                    pc[rows] = co
                    outer[name][b] = m334.k2_score_preds(pc, rows, ctx, BLOCKS[b])["mean"]
            n_in = int(sum(v >= BAR for v in infold.values()))
            n_out = {
                b: int(sum(v[b] >= BAR for v in outer.values())) for b in OUTER_BLOCKS
            }
            outer_means = {
                b: float(np.mean([v[b] for v in outer.values()])) for b in OUTER_BLOCKS
            }
            passes = bool(n_in >= 4 and all(n >= 3 for n in n_out.values()))
            entry = {
                "infold_argmax": infold_flag,
                "infold_collision": infold,
                "n_infold_blocks_pass": n_in,
                "outer_collision": outer,
                "outer_mean": outer_means,
                "outer_nfolds_pass": n_out,
                "passes_stability_rule": passes,
            }
            perT[f"T{T:g}"] = entry
            print(
                f"{label:12s} T={T:<4g} inblocks>=bar {n_in}/5 "
                f"[{','.join(f'{v:.4f}' for v in infold.values())}] "
                f"outer_pass {n_out} means { {k:round(v,4) for k,v in outer_means.items()} } "
                f"STABLE={passes}", flush=True,
            )
        report["cells"][label] = perT
    report["winners"] = [
        f"{lab}/{t}" for lab, perT in report["cells"].items()
        for t, e in perT.items() if e["passes_stability_rule"]
    ]
    report["any_stable"] = bool(report["winners"])
    report["elapsed_s"] = float(time.time() - t0)
    t = args.out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.out)
    print(f"winners={report['winners']} meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
