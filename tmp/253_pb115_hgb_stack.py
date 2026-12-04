#!/usr/bin/env python3
"""Nonlinear HGB stack with PB115: canonical in-fold gate + prompt-disjoint check.

Pre-declared experiment (no tuning on outer0). Four HistGradientBoostingClassifier
configurations are fitted on the z-scored signals
``base12 + pb115 + e2 + lo + lg + p2x_g1`` (18 signals -> 324 features), with a
19th-signal variant adding ``q8n_plain``. Cross-fitting is the canonical utkarsh
5-fold scheme (fit on 4 folds, predict the 5th); OOF log-probs are scored with
``canonical_gate.sample`` / ``canonical_gate.k2_groups`` on seeds 0-15 (canonical)
and the never-touched FRESH block 8000+. The best in-fold config is then fitted
on all rows OUTSIDE each prompt-disjoint outer fold and scored on that fold with
FRESH seeds only -- the decisive generalization check of docs/STATE.md §21/§22/§39.

Everything is reused, nothing duplicated: signal loading from
``tmp/250_signal_combo.py``, outer-fold rows/weight fitting/k2 scoring helper from
``tmp/246_candidate_multisplit.py``, sampler/scorer/atomic writer from
``scripts/canonical_gate.py``.

Usage::

    .venv/bin/python tmp/253_pb115_hgb_stack.py \
        --out assets/outputs/pb115_hgb_stack_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
TARGET = 0.765
CANON_SEEDS = tuple(range(16))
FRESH_SEEDS = tuple(range(8000, 20000, 16))  # same never-touched block as exp231
NEW_SIGNALS = ("pb115", "e2", "lo", "lg", "p2x_g1")
Q8N = "q8n_plain"
FULL_LINEAR_SIGNALS = ["pb115", "lo", "lg", "e2", "p2x_g1", Q8N]
LINEAR_REFERENCE = 0.7686101976670298  # docs/STATE.md §39, base12+5new+q8n, gate_nm

# Pre-declared configurations -- fixed before any result was seen.
CONFIGS: dict[str, dict[str, Any]] = {
    "l15_ml60": {
        "params": dict(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=60,
            l2_regularization=1.0,
            learning_rate=0.1,
            early_stopping=False,
            random_state=0,
        ),
        "add_q8n": False,
    },
    "l31_ml60": {
        "params": dict(
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=60,
            l2_regularization=1.0,
            learning_rate=0.1,
            early_stopping=False,
            random_state=0,
        ),
        "add_q8n": False,
    },
    "l31_ml20": {
        "params": dict(
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            learning_rate=0.1,
            early_stopping=False,
            random_state=0,
        ),
        "add_q8n": False,
    },
    "l31_ml60_q8n": {
        "params": dict(
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=60,
            l2_regularization=1.0,
            learning_rate=0.1,
            early_stopping=False,
            random_state=0,
        ),
        "add_q8n": True,
    },
}


def _load_local(name: str, filename: str):
    """Import a numbered ``tmp/`` script without duplicating its logic."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ms = _load_local("ms253", "246_candidate_multisplit.py")
sc = _load_local("sc253", "250_signal_combo.py")


def build_features(
    base: dict[str, np.ndarray], cands: dict[str, np.ndarray], add_q8n: bool
) -> tuple[np.ndarray, list[str]]:
    """Stack the pre-declared signals into the (N, 18/19*18) feature matrix."""
    names = list(base) + list(NEW_SIGNALS) + ([Q8N] if add_q8n else [])
    z = dict(base)
    z.update({n: cands[n] for n in names if n in cands})
    missing = [n for n in names if n not in z]
    if missing:
        raise KeyError(f"missing signals: {missing}")
    for n in names:
        if z[n].shape != (cg.context()["N"], cg.K) or not np.isfinite(z[n]).all():
            raise ValueError(f"signal {n} failed shape/finite check")
    return np.concatenate([z[n] for n in names], axis=1), names


def hgb_crossfit(X: np.ndarray, y: np.ndarray, folds: np.ndarray, params: dict) -> np.ndarray:
    """Fit HGB on 4 utkarsh folds and predict the 5th; return OOF log-probs."""
    p = np.zeros((len(y), cg.K), dtype=float)
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        model = HistGradientBoostingClassifier(**params)
        model.fit(X[tr], y[tr])
        p[te] = model.predict_proba(X[te])
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1.0, atol=1e-6):
        raise ValueError("HGB cross-fit produced invalid probabilities")
    return np.log(np.clip(p, 1e-12, 1.0))


def k2_oof(L: np.ndarray, ctx: dict[str, Any], seeds: tuple[int, ...]) -> dict[str, Any]:
    """Canonical per-fold k=2 plain-argmax BA using cg.sample/cg.k2_groups."""
    y, folds = ctx["y"], ctx["folds"]
    detail: dict[int, float] = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        lte = L[te]  # fold-local log-probs; `loc` below indexes THIS array
        groups = cg.k2_groups(te, ctx)
        accs = []
        for sd in seeds:
            s = cg.sample(groups, sd)
            loc = np.array([np.where(te == r)[0][0] for r in s])
            accs.append(float(balanced_accuracy_score(y[s], lte[loc].argmax(1))))
        detail[f] = float(np.mean(accs))
    return {"mean": float(np.mean(list(detail.values()))), "per_fold": detail}


def k2_rows(L: np.ndarray, ctx: dict[str, Any], rows: np.ndarray, seeds: tuple[int, ...]) -> float:
    """k=2 plain-argmax BA on one held-out prompt fold with fresh draws."""
    te = np.sort(rows)
    groups = cg.k2_groups(te, ctx)
    accs = []
    for sd in seeds:
        s = cg.sample(groups, sd)
        loc = np.array([np.where(te == r)[0][0] for r in s])
        accs.append(float(balanced_accuracy_score(ctx["y"][s], L[loc].argmax(1))))
    return float(np.mean(accs))


def evaluate_in_fold(
    base: dict[str, np.ndarray], cands: dict[str, np.ndarray], ctx: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, list[str]]]:
    """Score all pre-declared configs on the canonical in-fold gate."""
    results: dict[str, Any] = {}
    logprobs: dict[str, np.ndarray] = {}
    names_by_cfg: dict[str, list[str]] = {}
    for label, cfg in CONFIGS.items():
        X, names = build_features(base, cands, cfg["add_q8n"])
        lp = hgb_crossfit(X, ctx["y"], ctx["folds"], cfg["params"])
        can = k2_oof(lp, ctx, CANON_SEEDS)
        fresh = k2_oof(lp, ctx, FRESH_SEEDS)
        results[label] = {
            "params": cfg["params"],
            "signals": names,
            "n_features": int(X.shape[1]),
            "gate_canonical": can["mean"],
            "per_fold_canonical": can["per_fold"],
            "gate_fresh": fresh["mean"],
            "per_fold_fresh": fresh["per_fold"],
            "gain_vs_ref_canonical": can["mean"] - cg.REF,
            "gain_vs_linear_0_768610": can["mean"] - LINEAR_REFERENCE,
            "ge_target_canonical": bool(can["mean"] >= TARGET),
            "ge_target_fresh": bool(fresh["mean"] >= TARGET),
        }
        logprobs[label], names_by_cfg[label] = lp, names
        print(
            f"{label:14s} canon={can['mean']:.6f} fresh={fresh['mean']:.6f} "
            f"gain_vs_linear={can['mean'] - LINEAR_REFERENCE:+.6f}",
            flush=True,
        )
    return results, logprobs, names_by_cfg


def evaluate_outer(
    label: str,
    params: dict,
    base: dict[str, np.ndarray],
    cands: dict[str, np.ndarray],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    """Fit the stack OUTSIDE each prompt-disjoint outer fold, score with FRESH draws.

    Also fits the §39 linear combo on the same rows to give a directly comparable
    reference (prompt-disjoint mean 0.738865 for the 5-signal combo).
    """
    X, _ = build_features(base, cands, CONFIGS[label]["add_q8n"])
    folds: dict[str, Any] = {}
    for name in ("outer1", "outer2", "outer3", "outer4"):
        rows = ms.outer_rows(ctx, name)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        model = HistGradientBoostingClassifier(**params)
        model.fit(X[fit_rows], ctx["y"][fit_rows])
        lp = np.log(np.clip(model.predict_proba(X[rows]), 1e-12, 1.0))
        hgb = k2_rows(lp, ctx, rows, FRESH_SEEDS)
        # Linear reference, fitted on exactly the same rows, FRESH draws.
        lin = ms.score_outer(base, ctx, rows, [cands[n] for n in FULL_LINEAR_SIGNALS])
        folds[name] = {
            "n_rows": int(len(rows)),
            "hgb": hgb,
            "linear_full_q8n": lin["candidate"],
            "linear_base_fit_only": lin["base"],
            "hgb_gain_vs_linear": hgb - lin["candidate"],
            "hgb_npass": bool(hgb >= TARGET),
        }
        print(
            f"  {name}: hgb={hgb:.6f} linear+q8n={lin['candidate']:.6f} "
            f"gain={hgb - lin['candidate']:+.6f}",
            flush=True,
        )
    vals = np.array([v["hgb"] for v in folds.values()])
    lin_vals = np.array([v["linear_full_q8n"] for v in folds.values()])
    return {
        "protocol": "fit_outside_outer_fold_k2_plain_argmax_oracle_groups_fresh_seeds_8000",
        "per_fold": folds,
        "mean_outer1_4": float(vals.mean()),
        "min_outer1_4": float(vals.min()),
        "npass": int((vals >= TARGET).sum()),
        "linear_mean_outer1_4": float(lin_vals.mean()),
        "linear_npass": int((lin_vals >= TARGET).sum()),
        "mean_gain_vs_linear": float((vals - lin_vals).mean()),
        "ge_target_mean": bool(vals.mean() >= TARGET),
        "prior_full_combo_outer_mean_939": 0.738865,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the experiment, write an atomic meta JSON, and print exact numbers."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT / "pb115_hgb_stack_meta.json")
    args = p.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = sc.load_candidates()

    # Mandatory baseline reproduction gate (§39 REF).
    reproduced = cg.gate_nm(base, ctx)[0]
    if abs(reproduced - cg.REF) >= 1e-6:
        raise RuntimeError(f"baseline drift: {reproduced:.12f} != {cg.REF}")
    print(f"baseline reproduced: {reproduced:.12f}", flush=True)

    # Independent check of the §39 linear reference before any HGB fitting.
    linear, linear_folds = sc.run_combo(base, cands, FULL_LINEAR_SIGNALS[:])
    if abs(linear - LINEAR_REFERENCE) >= 1e-6:
        raise RuntimeError(f"linear reference drift: {linear:.12f} != {LINEAR_REFERENCE}")
    print(f"linear reference reproduced: {linear:.12f}", flush=True)

    cfg_results, logprobs, _ = evaluate_in_fold(base, cands, ctx)
    best = max(cfg_results, key=lambda k: cfg_results[k]["gate_canonical"])
    print(f"best in-fold config: {best}", flush=True)
    outer = evaluate_outer(best, CONFIGS[best]["params"], base, cands, ctx)

    report: dict[str, Any] = {
        "protocol": "pre_declared_hgb_stack_k2_crossfit_infold_plus_prompt_disjoint_outer",
        "baseline_ref": cg.REF,
        "baseline_reproduced": reproduced,
        "linear_reference_939": {
            "signals": FULL_LINEAR_SIGNALS[:],
            "gate": linear,
            "per_fold": linear_folds,
        },
        "canonical_seeds": [CANON_SEEDS[0], CANON_SEEDS[-1]],
        "fresh_seeds": [FRESH_SEEDS[0], FRESH_SEEDS[-1], len(FRESH_SEEDS)],
        "configs": cfg_results,
        "best_in_fold": best,
        "best_selection_criterion": "max gate_canonical (seeds 0-15) over 4 pre-declared configs",
        "best_outer_prompt_disjoint": outer,
        "target": TARGET,
        "ge_target_infold": bool(cfg_results[best]["gate_canonical"] >= TARGET),
        "ge_target_outer_mean": outer["ge_target_mean"],
        "submission": "NONE",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if args.out.parent.resolve() == OUT.resolve():
        cg.atomic(args.out.name, report)  # canonical atomic writer
    else:
        tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.out)
    print(
        f"BEST {best}: in-fold canon={cfg_results[best]['gate_canonical']:.6f} "
        f"fresh={cfg_results[best]['gate_fresh']:.6f} | outer1-4 mean="
        f"{outer['mean_outer1_4']:.6f} min={outer['min_outer1_4']:.6f} "
        f"npass={outer['npass']}/4 vs linear mean={outer['linear_mean_outer1_4']:.6f}",
        flush=True,
    )
    print(f"saved {args.out} in {report['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
