#!/usr/bin/env python3
"""Deployment-matched check: winning collision rule with TEXT-INFERRED groups.

The hidden test ships only id,text (1-3 passages/prompt, no prompt_id). This
re-scores the winning tmp/336 cell (glm_combo, T=2) with k=2 prompts inferred
label-free from passage text (tmp/257.infer_groups, k=150 -- pre-declared in
§47), comparing plain argmax vs the jtheyogi collision decoder on canonical +
FRESH 8000/16000 in-fold and prompt-disjoint outer1-4 on both FRESH blocks.

Light local CPU only; no xssh/GPU/download/test data, no outer0 tuning.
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
K_INFERRED = 150
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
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


m321 = _load("k3_337", "tmp/321_k3_decoder_sweep.py")
m257 = _load("inf_337", "tmp/257_pb115_inferred_groups.py")
m334 = _load("wave_337", "tmp/334_new_kernel_wave_rules.py")


def score_preds_inferred(preds: np.ndarray, rows: np.ndarray, groups: list[np.ndarray], seeds: list[int]) -> float:
    """k=2 sampled BA using text-inferred prompt groups (no prompt_id)."""
    gs = m257.groups_on_rows(groups, rows)
    accs: list[float] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        sel: list[int] = []
        for idx in gs:
            sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
        s = np.asarray(sel, dtype=int)
        accs.append(float(balanced_accuracy_score(cg.context()["y"][s], preds[s])))
    return float(np.mean(accs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "new_kernel_wave_collision_inferred_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    Z = m321.build_signal_sets()["glm_combo"]
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, K_INFERRED)
    links_full = m334.blind_neighbors(texts, ids, k=8)
    W = m257.crossfit_weights(Z, ctx)
    logits = W.sum(0)
    arg = logits.argmax(1)
    col = m334.apply_collision(softmax(T * logits, axis=1), arg, cg.CLASSES, links_full, ids)
    report: dict[str, Any] = {
        "combo": "glm_combo", "T": T, "k_inferred": K_INFERRED,
        "groups": "label-free TF-IDF word(1,2)+char(3,5), average linkage, k=150 (no prompt_id)",
        "in_fold": {}, "outer": {},
    }
    for bname, seeds in BLOCKS.items():
        vals: dict[str, float] = {}
        for f in range(5):
            te = np.where(ctx["folds"] == f)[0]
            vals[str(f)] = {
                "argmax": score_preds_inferred(arg, te, groups, seeds),
                "collision": score_preds_inferred(col, te, groups, seeds),
            }
        report["in_fold"][bname] = {
            "argmax": float(np.mean([v["argmax"] for v in vals.values()])),
            "collision": float(np.mean([v["collision"] for v in vals.values()])),
            "per_fold": vals,
        }
        print(f"in-fold {bname:10s} arg={report['in_fold'][bname]['argmax']:.6f} "
              f"col={report['in_fold'][bname]['collision']:.6f}", flush=True)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        loc = [ids[i] for i in rows]
        lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
        entry: dict[str, Any] = {}
        for bname, seeds in BLOCKS.items():
            lo = m257.crossfit_weights(
                Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)
            ).sum(0)[rows]
            _, co = m334.preds_with_rule(T * lo, rows, ctx, lk, loc, "collision")
            pc = np.full(ctx["N"], -1, dtype=int)
            pc[rows] = co
            pa = np.full(ctx["N"], -1, dtype=int)
            pa[rows] = lo.argmax(1)
            entry[bname] = {
                "argmax": score_preds_inferred(pa, rows, groups, seeds),
                "collision": score_preds_inferred(pc, rows, groups, seeds),
            }
        report["outer"][name] = entry
        print(f"outer {name:8s} " + " ".join(
            f"{b}:{v['argmax']:.4f}->{v['collision']:.4f}" for b, v in entry.items()), flush=True)
    report["elapsed_s"] = float(time.time() - t0)
    t = args.out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.out)
    print(f"meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
