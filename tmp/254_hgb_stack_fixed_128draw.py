#!/usr/bin/env python3
"""Fixed PB-115 nonlinear HGB stack — re-run with the 128-draw deployment protocol.

Reuses the bug-fixed functions of ``tmp/253_pb115_hgb_stack.py`` (the fold-local
indexing fix in ``k2_oof`` / ``k2_rows``: subset ``L[te]`` before local indexing)
and the 128-draw prompt-disjoint outer-fold protocol of ``tmp/72_outer_128draw.py``.
All four HGB configs are pre-declared in ``tmp/253_pb115_hgb_stack.py``; nothing is
tuned on outer0, no test data is read.

Protocol (single command, atomic meta):
  1. reproduce REF ``0.7436545527933395`` and the §39 linear reference
     ``0.7686101976670298`` (both hard asserts);
  2. for each pre-declared HGB config, cross-fit OOF log-probs on the 5 canonical
     prompt-disjoint utkarsh folds and ASSERT the full-train OOF argmax BA >= 0.5
     BEFORE any k=2 scoring -- this is the guard that catches the old indexing bug
     (the void run printed 0.06);
  3. select the best config by canonical seeds 0-15 (pre-declared criterion);
  4. score the best config on canonical 0-15 (16 draws) and on FRESH 8000 / 16000
     blocks at 16 and 128 draws;
  5. fit the best config OUTSIDE each prompt-disjoint outer1-4 fold and score with
     128 fresh draws (8000+) under ORACLE groups and label-free TF-IDF word+char /
     average-linkage INFERRED groups (k=150);
  6. reproduce the verified linear full+glm combo (§74: oracle 0.7578395 /
     inferred 0.75553175) under identical seeds and state the head-to-head verdict.

Light local CPU only: OMP_NUM_THREADS=1, single thread, no GPU, no xssh dispatch.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/254_hgb_stack_fixed_128draw.py \\
        --out assets/outputs/hgb_stack_fixed_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"


def _load(name: str, filename: str):
    """Import a numbered ``tmp/`` script without duplicating its logic."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hgb = _load("hgb253_fixed", "253_pb115_hgb_stack.py")  # bug-fixed functions
ms = _load("ms253_fixed", "246_candidate_multisplit.py")
o72 = _load("o72_fixed", "72_outer_128draw.py")

TARGET = 0.765
# §74 verified linear full+glm, 128 draws, prompt-disjoint outer1-4.
LINEAR_GLM_ORACLE_74 = 0.7578395
LINEAR_GLM_INFERRED_74 = 0.75553175
# §73 verified in-fold 128-draw levels (for context in the verdict).
LINEAR_GLM_FRESH8K_128_73 = 0.7609325421002523
LINEAR_GLM_FRESH16K_128_73 = 0.7595214654339482
LINEAR_FULL_FRESH8K_128_73 = 0.7496704252888287
LINEAR_FULL_FRESH16K_128_73 = 0.7475164785216486

# Pre-declared seed blocks: (name, first seed, n draws).
SEED_BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("canon_0_16", 0, 16),
    ("fresh_8000_16", 8000, 16),
    ("fresh_8000_128", 8000, 128),
    ("fresh_16000_16", 16000, 16),
    ("fresh_16000_128", 16000, 128),
)
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")

# Pre-declared HGB hyper-parameters (verbatim from §42 / tmp/253): assert below.
DECLARED = dict(max_iter=100, l2_regularization=1.0, learning_rate=0.1)


def _seeds(start: int, n: int) -> tuple[int, ...]:
    return tuple(range(start, start + n))


def _score_block(L: np.ndarray, ctx: dict[str, Any], start: int, n: int) -> dict[str, Any]:
    """k=2 plain-argmax BA for one seed block, using the FIXED fold-local indexing."""
    r = hgb.k2_oof(L, ctx, _seeds(start, n))
    return {"mean": r["mean"], "per_fold": r["per_fold"], "n_draws": n}


def _linear_glm_outer(ctx: dict[str, Any], base: dict[str, np.ndarray],
                      cands: dict[str, np.ndarray], rows: np.ndarray,
                      infer: list[np.ndarray]) -> dict[str, float]:
    """Reproduce §74's linear full+glm outer score under identical 8000+ / 128 draws."""
    names = ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"]
    Z = dict(base)
    for name in names:
        Z[name] = cands[name]
    fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
    W = ms.fit_weights(Z, ctx, fit_rows)
    oracle = o72.score_outer(W, ctx, rows, ctx["groups"], 8000, 128)
    inferred = o72.score_outer(W, ctx, rows, infer, 8000, 128)
    return {"oracle": float(oracle.mean()), "inferred": float(inferred.mean())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT / "hgb_stack_fixed_meta.json")
    args = p.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = o72.load_cands()  # pb115, q8n_plain, glm, e2, lo, lg, p2x_g1

    # --- step 1: frozen reference reproductions (hard asserts) -------------
    reproduced = cg.gate_nm(base, ctx)[0]
    if abs(reproduced - cg.REF) >= 1e-6:
        raise RuntimeError(f"baseline drift: {reproduced:.12f} != {cg.REF}")
    print(f"REF reproduced: {reproduced:.12f}", flush=True)
    linear, _ = hgb.sc.run_combo(base, cands, hgb.FULL_LINEAR_SIGNALS[:])
    if abs(linear - hgb.LINEAR_REFERENCE) >= 1e-6:
        raise RuntimeError(f"linear reference drift: {linear:.12f} != {hgb.LINEAR_REFERENCE}")
    print(f"§39 linear reference reproduced: {linear:.12f}", flush=True)

    # --- steps 2 & 3: cross-fit each pre-declared config, guard, select ----
    selection: dict[str, Any] = {}
    logprobs: dict[str, np.ndarray] = {}
    for label, cfg in hgb.CONFIGS.items():
        params = cfg["params"]
        for key, val in DECLARED.items():
            if params.get(key) != val:
                raise RuntimeError(f"{label}: pre-declared {key}={val} != {params.get(key)}")
        if params.get("early_stopping") is not False or params.get("random_state") != 0:
            raise RuntimeError(f"{label}: early_stopping/random_state drift")
        X, names = hgb.build_features(base, cands, cfg["add_q8n"])
        lp = hgb.hgb_crossfit(X, ctx["y"], ctx["folds"], params)
        # MANDATORY indexing-bug guard -- BEFORE any k=2 scoring.
        oof_argmax_ba = float(balanced_accuracy_score(ctx["y"], lp.argmax(1)))
        if oof_argmax_ba < 0.5:
            raise RuntimeError(
                f"{label}: full-train OOF argmax BA {oof_argmax_ba:.6f} < 0.5 "
                "-- indexing/normalization bug (void run printed ~0.06)"
            )
        can = hgb.k2_oof(lp, ctx, _seeds(0, 16))
        selection[label] = {
            "params": params,
            "signals": names,
            "n_features": int(X.shape[1]),
            "oof_argmax_ba_full_train": oof_argmax_ba,
            "gate_canonical_0_15": can["mean"],
            "per_fold_canonical": can["per_fold"],
        }
        logprobs[label] = lp
        print(
            f"{label:14s} OOF_argmax={oof_argmax_ba:.6f} (PASS>=0.5) "
            f"canon0-15={can['mean']:.6f}",
            flush=True,
        )

    best = max(selection, key=lambda k: selection[k]["gate_canonical_0_15"])
    print(f"best in-fold config (canonical 0-15): {best}", flush=True)

    # --- step 4: detailed seed/draw blocks for the selected config --------
    L = logprobs[best]
    blocks = {name: _score_block(L, ctx, start, n) for name, start, n in SEED_BLOCKS}
    for name, _, n in SEED_BLOCKS:
        print(f"  {name:16s} {n:3d} draws = {blocks[name]['mean']:.6f}", flush=True)

    # --- step 5: prompt-disjoint outer1-4, oracle + inferred k=150, 128 --
    X, _ = hgb.build_features(base, cands, hgb.CONFIGS[best]["add_q8n"])
    texts = [str(t) for t in ctx["train"]["text"]]
    infer = o72.inferred_groups(ctx, texts, k=150)
    outer_folds: dict[str, Any] = {}
    glm_folds: dict[str, Any] = {}
    for name in OUTER_FOLDS:
        rows = ms.outer_rows(ctx, name)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        model = HistGradientBoostingClassifier(**hgb.CONFIGS[best]["params"])
        model.fit(X[fit_rows], ctx["y"][fit_rows])
        lp_o = np.log(np.clip(model.predict_proba(X[rows]), 1e-12, 1.0))
        # score_outer indexes W[:, rows] with GLOBAL row ids -> scatter to full length.
        lp_full = np.zeros((ctx["N"], cg.K), dtype=float)
        lp_full[rows] = lp_o
        oracle = o72.score_outer(lp_full[None], ctx, rows, ctx["groups"], 8000, 128)
        inferred = o72.score_outer(lp_full[None], ctx, rows, infer, 8000, 128)
        glm = _linear_glm_outer(ctx, base, cands, rows, infer)
        outer_folds[name] = {
            "n_rows": int(len(rows)),
            "oracle": float(oracle.mean()),
            "inferred": float(inferred.mean()),
            "linear_glm_oracle": glm["oracle"],
            "linear_glm_inferred": glm["inferred"],
        }
        glm_folds[name] = glm
        print(
            f"  {name}: HGB oracle={oracle.mean():.6f} inferred={inferred.mean():.6f} "
            f"| linear+glm oracle={glm['oracle']:.6f} inferred={glm['inferred']:.6f}",
            flush=True,
        )

    hgb_o = np.array([outer_folds[f]["oracle"] for f in OUTER_FOLDS])
    hgb_i = np.array([outer_folds[f]["inferred"] for f in OUTER_FOLDS])
    glm_o = np.array([glm_folds[f]["oracle"] for f in OUTER_FOLDS])
    glm_i = np.array([glm_folds[f]["inferred"] for f in OUTER_FOLDS])
    outer_summary = {
        "hgb_oracle_mean": float(hgb_o.mean()),
        "hgb_inferred_mean": float(hgb_i.mean()),
        "hgb_oracle_min": float(hgb_o.min()),
        "hgb_oracle_npass": int((hgb_o >= TARGET).sum()),
        "hgb_inferred_npass": int((hgb_i >= TARGET).sum()),
        "linear_glm_oracle_mean": float(glm_o.mean()),
        "linear_glm_inferred_mean": float(glm_i.mean()),
        "linear_glm_oracle_mean_74": LINEAR_GLM_ORACLE_74,
        "linear_glm_inferred_mean_74": LINEAR_GLM_INFERRED_74,
        "gain_vs_linear_glm_oracle": float(hgb_o.mean() - glm_o.mean()),
        "gain_vs_linear_glm_inferred": float(hgb_i.mean() - glm_i.mean()),
        "per_fold": outer_folds,
    }
    # Protocol sanity: our reproduced linear+glm outer means must match §74.
    if abs(glm_o.mean() - LINEAR_GLM_ORACLE_74) > 2e-6:
        raise RuntimeError(f"§74 oracle repro drift: {glm_o.mean():.9f}")
    if abs(glm_i.mean() - LINEAR_GLM_INFERRED_74) > 2e-6:
        raise RuntimeError(f"§74 inferred repro drift: {glm_i.mean():.9f}")
    print(
        f"outer1-4 mean: HGB oracle={hgb_o.mean():.6f} inferred={hgb_i.mean():.6f} "
        f"| linear+glm oracle={glm_o.mean():.6f} inferred={glm_i.mean():.6f}",
        flush=True,
    )

    # --- verdict: beat linear combo on FRESH 128-draw AND outer BA? --------
    fresh128_beats = all(
        blocks[b]["mean"] > ref
        for b, ref in (
            ("fresh_8000_128", LINEAR_GLM_FRESH8K_128_73),
            ("fresh_16000_128", LINEAR_GLM_FRESH16K_128_73),
        )
    )
    outer_beats = (
        outer_summary["gain_vs_linear_glm_oracle"] > 0
        and outer_summary["gain_vs_linear_glm_inferred"] > 0
    )
    beats_linear = bool(fresh128_beats and outer_beats)
    report: dict[str, Any] = {
        "protocol": "fixed_hgb_stack_253_re_run_128draw_deployment",
        "bug_fix": "k2_oof/k2_rows use L[te] before fold-local loc indexing (tmp/253)",
        "baseline_ref": cg.REF,
        "baseline_reproduced": reproduced,
        "linear_reference_939": linear,
        "pre_declared_configs": DECLARED,
        "leaf_configs": list(hgb.CONFIGS),
        "config_selection": selection,
        "best_in_fold": best,
        "best_selection_criterion": "max gate_canonical_0_15 over 4 pre-declared configs",
        "oof_argmax_guard": "full-train OOF argmax BA >= 0.5 asserted for every config before k=2",
        "seed_blocks": {name: {"start": start, "n_draws": n} for name, start, n in SEED_BLOCKS},
        "best_config_seed_blocks": blocks,
        "prompt_disjoint_outer_128draw": outer_summary,
        "linear_full_glm_reference_74": {
            "oracle": LINEAR_GLM_ORACLE_74,
            "inferred": LINEAR_GLM_INFERRED_74,
            "fresh_8000_128": LINEAR_GLM_FRESH8K_128_73,
            "fresh_16000_128": LINEAR_GLM_FRESH16K_128_73,
            "fresh_8000_128_full_18sig": LINEAR_FULL_FRESH8K_128_73,
            "fresh_16000_128_full_18sig": LINEAR_FULL_FRESH16K_128_73,
        },
        "verdict": {
            "fresh128_beats_linear_glm": bool(fresh128_beats),
            "outer_beats_linear_glm": bool(outer_beats),
            "beats_linear_on_fresh128_and_outer": beats_linear,
            "best_fresh128": max(blocks["fresh_8000_128"]["mean"],
                                 blocks["fresh_16000_128"]["mean"]),
            "best_fresh16k128": blocks["fresh_16000_128"]["mean"],
            "ge_target_any_fresh128": bool(
                blocks["fresh_8000_128"]["mean"] >= TARGET
                or blocks["fresh_16000_128"]["mean"] >= TARGET
            ),
            "ge_target_outer_oracle": bool(outer_summary["hgb_oracle_mean"] >= TARGET),
            "ge_target_outer_inferred": bool(outer_summary["hgb_inferred_mean"] >= TARGET),
        },
        "target": TARGET,
        "submission": "NONE",
        "tier": "NONE",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    cg.atomic(args.out.name, report)
    print(
        f"VERDICT beats_linear(fresh128 AND outer)={beats_linear}: best={best} "
        f"fresh8k128={blocks['fresh_8000_128']['mean']:.6f} "
        f"fresh16k128={blocks['fresh_16000_128']['mean']:.6f} "
        f"outer_oracle={hgb_o.mean():.6f} outer_inferred={hgb_i.mean():.6f}",
        flush=True,
    )
    print(f"saved {args.out} in {report['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
