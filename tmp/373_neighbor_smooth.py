#!/usr/bin/env python3
"""LABEL-FREE TRANSDUCTIVE NEIGHBOR-SMOOTH DECODER -- pre-declared light CPU test.

HYPOTHESIS: smooth each row's predicted log-probabilities over its text-similar
neighbours (the exact mutual top-k TF-IDF word(1,2)+char_wb(4,5) graph of
``tmp/334::blind_neighbors``), then re-argmax.  The neighbour graph uses TEXT
ONLY -- zero labels in the rule -- so this is a label-free transductive decoder.
Test whether it adds k=2 decision signal where the sibling-collision decoder
(STATE §§69-82) fails, and whether it clears F1/F2/F3-style guards.

PRE-DECLARATION -- frozen before ANY score is computed (no outer0 tuning, no
seed selection, no post-hoc choice of alpha/set):
  * Signal sets, in fixed order:
      base12        = canonical_gate.base_z() 12 signals (tmp/321 definition)
      pb115         = base12 + pb115            (tmp/321 definition)
      pb115_glm     = pb115 + glm_marginal_0.60 ONLY, no base12/e2/p2x_g1/q8n/lo/lg
                      (STATE §81 clean pair; tmp/345::build_clean_pair verbatim)
      glm_combo     = base12 + pb115,lo,lg,e2,p2x_g1,q8n_plain,glm(0.50)
                      (STATE §69; tmp/321::build_signal_sets verbatim)
      clean_only    = pb115,e2,p2x_g1,q8n_plain + glm_marginal_0.60, NO base12/lo/lg
                      (STATE §80; tmp/343::build_clean_only verbatim)
  * Smoothing weights alpha in {0.25, 0.5, 1.0}.  Rule, declared once:
      lp = log_softmax(ensemble logits); mean_lp[i] = UNWEIGHTED arithmetic mean
      of lp[j] over the mutual neighbours j of row i; similarity scores are used
      ONLY inside blind_neighbors (gate s >= 0.08), never as smoothing weights;
      a row with zero neighbours keeps its own lp (no imputation of any value).
      smoothed_lp = (1-alpha)*lp + alpha*mean_lp ; prediction = argmax(smoothed_lp).
  * Ensemble logits: exact cross-fitted, TS-pinned (0.45) 4-restart Nelder-Mead
      weights via tmp/257::crossfit_weights (bit-identical to gate_nm); outer1-4
      are scored with weights fitted on the other rows (fit outside each fold).
  * Neighbour graph: full 2699 rows for in-fold/outer0; rebuilt on the outer rows
      ONLY for each prompt-disjoint outer fold (as in tmp/334).  Always text-only.
  * Evaluation: k=2 prompt-group PLAIN argmax BA via tmp/334::k2_score_preds /
      tmp/321::{sample_k,k_groups}.  Seed blocks canonical 0-15, untouched FRESH
      8000-8015 and 16000-16015; prompt-disjoint outer1-4 on FRESH 8000.
  * F1 outer0: computed exactly as canonical_gate.guarded_accept does (accuracy
      of the smoothed assembled OOF on ctx["m0"]); guarded_accept is called
      verbatim on the smoothed matrix and its F1 is asserted against a direct
      computation.  Gain = smoothed BA - same-set unsmoothed argmax BA.
  * CLAIM RULE (fixed, no tuning): accept a (set, alpha) cell iff
        F1_outer0 < 0.75  AND  gain > +0.005 on EACH of the three in-fold blocks
        (stability across BOTH fresh blocks included)  AND  outer-mean gain
        > +0.005  AND  >= 3/4 outer folds have a positive gain.
      If no cell satisfies this, refute honestly; no promotion, no ledger/nbs
      change, no push, no submit, no fabricated score.

Reuse (verbatim, nothing reimplemented): tmp/334::{blind_neighbors,k2_score_preds},
scripts/canonical_gate.py::{context,baseline,gate_nm,guarded_accept,normz,
BASE_REFERENCE_WEIGHTS}, tmp/257::crossfit_weights, tmp/250::load_candidates,
tmp/321::{sample_k,k_groups,build_signal_sets}, tmp/246::outer_rows,
tmp/343::build_clean_only, tmp/345::build_clean_pair.

Light local CPU only (OMP_NUM_THREADS=1).  No GPU, no xssh, no download, no
test data, no Kaggle write.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/373_neighbor_smooth.py \
      --out assets/outputs/neighbor_smooth_meta.json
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
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

# ---- PRE-DECLARATION (frozen before any score) -------------------------------
SET_ORDER = ("base12", "pb115", "pb115_glm", "glm_combo", "clean_only")
ALPHAS = (0.25, 0.5, 1.0)
CANON = list(range(16))
FRESH8 = list(range(8000, 8016))
FRESH16 = list(range(16000, 16016))
OUTERS = ("outer1", "outer2", "outer3", "outer4")
BLOCKS = (("canonical", CANON), ("fresh8000", FRESH8), ("fresh16000", FRESH16))
K_NEIGHBORS = 8
BAR = 0.765
CLAIM_GAIN = 0.005


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m334 = _load("wave_373", "tmp/334_new_kernel_wave_rules.py")
m257 = _load("inferred_373", "tmp/257_pb115_inferred_groups.py")
m250 = _load("signal_combo_373", "tmp/250_signal_combo.py")
m321 = _load("k3_373", "tmp/321_k3_decoder_sweep.py")
m246 = _load("multisplit_373", "tmp/246_candidate_multisplit.py")
m343 = _load("cleanonly_373", "tmp/343_clean_only_collision.py")
m345 = _load("cleanpair_373", "tmp/345_pb115_glm_collision.py")


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def build_sets(ctx: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Assemble the five pre-declared z-scored signal dictionaries."""
    src = m321.build_signal_sets()  # base12 / pb115 / glm_combo, verbatim (§69)
    for name in ("base12", "pb115", "glm_combo"):
        if name not in src:
            raise RuntimeError(f"tmp/321 signal set missing: {name}")
    sets = {
        "base12": src["base12"],
        "pb115": src["pb115"],
        "pb115_glm": m345.build_clean_pair(ctx),  # §81 clean pair, verbatim
        "glm_combo": src["glm_combo"],
        "clean_only": m343.build_clean_only(ctx),  # §80, verbatim
    }
    for name in SET_ORDER:
        for key, arr in sets[name].items():
            if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
                raise RuntimeError(f"{name}/{key}: non-finite or misaligned signal")
    return {name: sets[name] for name in SET_ORDER}


def neighbor_mean(
    lp: np.ndarray,
    links: dict[str, list[tuple[int, float]]],
    ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted mean of neighbour log-probs; empty neighbour set -> own lp.

    ``links`` values are indices LOCAL to ``lp`` (global for the full graph;
    subset-local when the graph was rebuilt on one outer fold).  No value is
    ever imputed: a row without neighbours simply keeps its own log-probs.
    """
    if lp.ndim != 2 or lp.shape[1] != cg.K or not np.isfinite(lp).all():
        raise RuntimeError("neighbor_mean: non-finite log-prob matrix")
    mean = lp.copy()
    counts = np.zeros(lp.shape[0], dtype=int)
    for i, ident in enumerate(ids):
        nbrs = links.get(str(ident), [])
        if not nbrs:
            continue
        idx = np.asarray([j for j, _ in nbrs], dtype=int)
        if (idx < 0).any() or (idx >= lp.shape[0]).any():
            raise RuntimeError("neighbor index outside local log-prob matrix")
        mean[i] = lp[idx].mean(axis=0)
        counts[i] = len(idx)
    return mean, counts


def score_preds_in_fold(
    preds: np.ndarray, ctx: dict[str, Any], seeds: list[int]
) -> dict[str, Any]:
    """Mean over the 5 utkarsh folds of tmp/334::k2_score_preds (oracle groups)."""
    detail: dict[int, float] = {}
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        detail[f] = m334.k2_score_preds(preds, te, ctx, seeds)["mean"]
    return {
        "mean": float(np.mean(list(detail.values()))),
        "per_fold": {int(f): float(v) for f, v in detail.items()},
    }


def f1_outer0_direct(preds: np.ndarray, ctx: dict[str, Any]) -> float:
    """Exactly canonical_gate.guarded_accept's F1 statistic."""
    return float((preds[ctx["m0"]] == ctx["y"][ctx["m0"]]).mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "neighbor_smooth_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    base = cg.baseline(ctx)
    ref = float(base["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref} != {cg.REF}")
    print(f"REF reproduced: {ref:.16f}", flush=True)

    # Print the frozen pre-declaration BEFORE any new score is computed.
    print(
        "PREDECLARED sets=" + ",".join(SET_ORDER)
        + f" alphas={ALPHAS} k_neighbors={K_NEIGHBORS}"
        + f" blocks=canon[0,15]/fresh8000[8000,8015]/fresh16000[16000,16015]"
        + f" outer={OUTERS} claim_gain>{CLAIM_GAIN} bar={BAR}",
        flush=True,
    )

    sets = build_sets(ctx)
    ids_all = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    if len(ids_all) != ctx["N"] or len(texts) != ctx["N"]:
        raise RuntimeError("text/id length mismatch")
    links_full = m334.blind_neighbors(texts, ids_all, k=K_NEIGHBORS)
    n_links = int(sum(len(v) for v in links_full.values()))
    print(f"full neighbour graph: {n_links} mutual links (text only)", flush=True)

    Wcache: dict[tuple[str, str], np.ndarray] = {}

    def get_W(name: str, outer: str | None) -> np.ndarray:
        key = (name, outer or "infold")
        if key not in Wcache:
            fit_rows = (
                None
                if outer is None
                else np.setdiff1d(np.arange(ctx["N"]), m246.outer_rows(ctx, outer))
            )
            Wcache[key] = m257.crossfit_weights(sets[name], ctx, fit_rows)
        return Wcache[key]

    report: dict[str, Any] = {
        "experiment": "label-free transductive log-prob neighbour smoothing",
        "script": "tmp/373_neighbor_smooth.py",
        "protocol": (
            "k=2 oracle prompt-group plain argmax; exact cross-fitted TS-pinned "
            "(0.45) 4-restart NM weights; text-only mutual top-8 TF-IDF "
            "word(1,2)+char_wb(4,5) neighbours; smoothing on log-prob scale; "
            "canonical 0-15 + untouched FRESH 8000/16000; prompt-disjoint "
            "outer1-4 fit outside each fold on FRESH 8000; F1 outer0 via "
            "canonical_gate.guarded_accept. Pre-declared, no outer0 tuning."
        ),
        "predeclared": {
            "sets": {
                "base12": "canonical_gate.base_z (12 signals; tmp/321)",
                "pb115": "base12 + pb115 (tmp/321)",
                "pb115_glm": "pb115 + glm_marginal_0.60 ONLY (STATE §81; tmp/345::build_clean_pair)",
                "glm_combo": "base12 + pb115,lo,lg,e2,p2x_g1,q8n_plain,glm_marginal_0.50 "
                "(STATE §69; tmp/321::build_signal_sets)",
                "clean_only": "pb115,e2,p2x_g1,q8n_plain + glm_marginal_0.60; NO base12/lo/lg "
                "(STATE §80; tmp/343::build_clean_only)",
            },
            "alphas": list(ALPHAS),
            "smoothing": (
                "smoothed_lp=(1-alpha)*log_softmax(logits)+alpha*unweighted_mean(neighbour lp); "
                "similarity used only as blind_neighbors s>=0.08 gate, not as weight; "
                "empty neighbour set keeps own lp (no imputation)"
            ),
            "neighbor_builder": "tmp/334::blind_neighbors (k=8, text only, zero labels)",
            "seed_blocks": {
                "canonical": [CANON[0], CANON[-1]],
                "fresh8000": [FRESH8[0], FRESH8[-1]],
                "fresh16000": [FRESH16[0], FRESH16[-1]],
            },
            "outer_folds": list(OUTERS),
            "claim_rule": (
                "F1_outer0<0.75 AND gain>+0.005 on canonical AND both FRESH blocks "
                "AND outer-mean gain>+0.005 AND >=3/4 outer folds with positive gain"
            ),
            "pass_bar": BAR,
            "compute": "light local CPU only (OMP_NUM_THREADS=1); no GPU/xssh/download/test data",
        },
        "ref": cg.REF,
        "ref_reproduced": ref,
        "full_neighbour_graph_links": n_links,
        "signal_names": {name: list(sets[name].keys()) for name in SET_ORDER},
        "results": {},
    }
    atomic_json(args.out, report)

    best_gain = -float("inf")
    accepted: list[str] = []

    for name in SET_ORDER:
        W = get_W(name, None)
        logits = W.sum(0)
        if logits.shape != (ctx["N"], cg.K) or not np.isfinite(logits).all():
            raise RuntimeError(f"{name}: non-finite assembled logits")
        lp = log_softmax(logits, axis=1)
        mean_lp, counts = neighbor_mean(lp, links_full, ids_all)
        arg = logits.argmax(1)
        f1_unsm = f1_outer0_direct(arg, ctx)
        ctrl = {
            "f1_outer0": f1_unsm,
            "blocks": {bname: score_preds_in_fold(arg, ctx, seeds) for bname, seeds in BLOCKS},
        }
        set_entry: dict[str, Any] = {
            "unsmoothed_control": ctrl,
            "n_rows_without_neighbours": int((counts == 0).sum()),
            "alphas": {},
        }
        print(
            f"{name:11s} unsmoothed F1={f1_unsm:.6f} "
            + " ".join(f"{b}={ctrl['blocks'][b]['mean']:.6f}" for b, _ in BLOCKS),
            flush=True,
        )

        for a in ALPHAS:
            lp_s = (1.0 - a) * lp + a * mean_lp
            if not np.isfinite(lp_s).all():
                raise RuntimeError(f"{name}/alpha={a}: non-finite smoothed log-probs")
            pred = lp_s.argmax(1)

            # F1 exactly as guarded_accept computes it; call the canonical helper
            # verbatim and assert it equals the direct statistic.
            guard = cg.guarded_accept(lp_s, f"{name}_a{a}", ctx, base)
            f1_s = float(guard["outer0"])
            if abs(f1_s - f1_outer0_direct(pred, ctx)) > 1e-12:
                raise RuntimeError(f"{name}/alpha={a}: guarded_accept F1 mismatch")

            blocks: dict[str, Any] = {}
            for bname, seeds in BLOCKS:
                s_res = score_preds_in_fold(pred, ctx, seeds)
                u_mean = ctrl["blocks"][bname]["mean"]
                blocks[bname] = {
                    "unsmoothed": u_mean,
                    "smoothed": s_res["mean"],
                    "gain": s_res["mean"] - u_mean,
                    "smoothed_per_fold": s_res["per_fold"],
                }

            outer_detail: dict[str, Any] = {}
            for oname in OUTERS:
                rows = m246.outer_rows(ctx, oname)
                lo = get_W(name, oname).sum(0)[rows]
                if not np.isfinite(lo).all():
                    raise RuntimeError(f"{name}/{oname}: non-finite outer logits")
                lpo = log_softmax(lo, axis=1)
                ids_o = [ids_all[i] for i in rows]
                links_o = m334.blind_neighbors([texts[i] for i in rows], ids_o, k=K_NEIGHBORS)
                mpo, co = neighbor_mean(lpo, links_o, ids_o)
                pa = np.full(ctx["N"], -1, dtype=int)
                pc = np.full(ctx["N"], -1, dtype=int)
                pa[rows] = lo.argmax(1)
                pc[rows] = ((1.0 - a) * lpo + a * mpo).argmax(1)
                sa = m334.k2_score_preds(pa, rows, ctx, FRESH8)["mean"]
                sc = m334.k2_score_preds(pc, rows, ctx, FRESH8)["mean"]
                outer_detail[oname] = {
                    "n_rows": int(len(rows)),
                    "unsmoothed": sa,
                    "smoothed": sc,
                    "gain": sc - sa,
                    "n_rows_without_neighbours": int((co == 0).sum()),
                }
            gains_o = [outer_detail[o]["gain"] for o in OUTERS]
            outer_summary = {
                "mean_gain": float(np.mean(gains_o)),
                "n_positive_gain": int(sum(g > 0 for g in gains_o)),
                "n_gain_gt_0_005": int(sum(g > CLAIM_GAIN for g in gains_o)),
                "per_fold": outer_detail,
            }

            gains_b = {b: blocks[b]["gain"] for b, _ in BLOCKS}
            fresh_both_positive = bool(
                gains_b["fresh8000"] > 0 and gains_b["fresh16000"] > 0
            )
            crit = {
                "F1_outer0_lt_0_75": bool(f1_s < 0.75),
                "gain_gt_0_005_all_three_infold": bool(
                    all(g > CLAIM_GAIN for g in gains_b.values())
                ),
                "fresh_blocks_stable": fresh_both_positive,
                "outer_mean_gain_gt_0_005": bool(outer_summary["mean_gain"] > CLAIM_GAIN),
                "outer_ge_3_of_4_positive_gain": bool(outer_summary["n_positive_gain"] >= 3),
            }
            claim = bool(all(crit.values()))
            if claim:
                accepted.append(f"{name}|alpha={a}")
            best_gain = max(best_gain, max(gains_b.values()), outer_summary["mean_gain"])

            set_entry["alphas"][f"alpha_{a}"] = {
                "f1_outer0_smoothed": f1_s,
                "f1_outer0_unsmoothed": f1_unsm,
                "guard": {
                    "outer0": guard["outer0"],
                    "corr": guard["corr"],
                    "gate": guard["gate"],
                    "gain": guard["gain"],
                    "F1": guard["F1"],
                    "F2": guard["F2"],
                    "F3": guard["F3"],
                    "all_guards_pass": guard["all_guards_pass"],
                },
                "blocks": blocks,
                "outer_fresh8000": outer_summary,
                "claim_criteria": crit,
                "claim": claim,
            }
            report["results"][name] = set_entry
            atomic_json(args.out, report)
            print(
                f"  alpha={a:4.2f} F1={f1_s:.6f} "
                + " ".join(f"{b}={blocks[b]['smoothed']:.6f}({gains_b[b]:+.6f})" for b, _ in BLOCKS)
                + f" outerF8={outer_summary['mean_gain']:+.6f} "
                + f"pos={outer_summary['n_positive_gain']}/4 claim={claim}",
                flush=True,
            )

    report["verdict"] = {
        "accepted_cells": accepted,
        "any_claim_passes": bool(accepted),
        "best_gain_seen": float(best_gain),
        "note": (
            "Claim requires F1<0.75, gain>+0.005 on all three in-fold blocks "
            "(both FRESH included), outer-mean gain>+0.005 and >=3/4 positive "
            "outer folds. Empty means refuted; no promotion."
        ),
    }
    report["elapsed_s"] = float(time.time() - t0)
    atomic_json(args.out, report)
    print(f"saved {args.out} in {report['elapsed_s']:.1f}s", flush=True)
    print(json.dumps(report["verdict"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
