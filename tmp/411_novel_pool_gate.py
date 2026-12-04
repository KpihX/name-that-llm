#!/usr/bin/env python3
"""Canonical gate + fresh-seed/outer-fold stability for the two novel-pool arms.

PURPOSE
-------
Consume the three fold-held OOF matrices produced on the remote xssh host by
``tmp/410_novel_pool_oof.py`` (``no_new_pool`` control, ``stage1_only``,
``plus_newauth``) and evaluate them under the EXACT canonical protocol:

  1. Reproduce the frozen REF (``0.7436545527933395``) with ``cg.baseline``;
     abort on any drift. No evaluation on outer0 for weight fitting.
  2. F1/F2/F3 guard via ``scripts/canonical_gate.py:guarded_accept``
     (outer0 accuracy < 0.75, corr < 0.88, cross-fitted gain > +0.005).
  3. Five pre-declared seed blocks (canonical 0-15 plus four untouched fresh
     8000/16000/24000/32000 blocks) and prompt-disjoint outer1-4 on two fresh
     blocks, fitted strictly on the other four prompt folds. No tuning.
  4. Report honest pass/no-pass; compare to REF and ledger BASELINE cv
     0.751648; attribute the delta to the new pools via the control arm.

This is intentionally light local CPU (the heavy TF-IDF/SVC fits happen only on
the xssh host); no GPU, no test data, no Kaggle push/submit.

ARGS
----
  --oof-dir   directory with ``<arm>_oof.npy`` / ``<arm>_train_meta.json``
              (default assets/outputs, after copying the remote artifacts back)
  --out       atomic JSON report destination
  --arms      subset of the three arms (default all)

RETURN
------
Writes an atomic JSON meta with guards, per-block/outer means, winners and an
honest verdict; prints a compact table. Exit 0 on success, 2 on drift/data error.

EXAMPLES
--------
    OMP_NUM_THREADS=1 .venv/bin/python tmp/411_novel_pool_gate.py \\
        --oof-dir assets/outputs \\
        --out assets/outputs/410_novel_pool_gate_meta.json

    .venv/bin/python tmp/411_novel_pool_gate.py --arms stage1_only plus_newauth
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395
LEDGER_BASELINE_CV = 0.751648
ARMS = ("no_new_pool", "stage1_only", "plus_newauth")


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp/ experiment module under a stable alias.

    Args:
        alias: module alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('r323_411', '323_fresh_stable_gate.py')  # doctest: +SKIP
        >>> m.PASS_BAR  # doctest: +SKIP
        0.765
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic_json(dest: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object (temp file + os.replace)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)


def evaluate_arm(
    arm: str,
    arr: np.ndarray,
    ctx: dict[str, Any],
    base_result: dict[str, Any],
    base: dict[str, np.ndarray],
    r323: Any,
    r257: Any,
    r246: Any,
    sc: Any,
) -> dict[str, Any]:
    """Guard one arm and score all five pre-declared combinations.

    Args:
        arm: arm name.
        arr: (2699,18) OOF log-probs in CLASSES order.
        ctx, base_result, base: canonical context, baseline result and z signals.
        r323, r257, r246, sc: imported helper modules (379 pattern).

    Returns:
        Dict with guard, seed-block/outer summaries and winners.

    Examples::

        >>> entry = evaluate_arm('stage1_only', arr, ctx, b, z, m323, m257, m246, sc)  # doctest: +SKIP
        >>> 'guard' in entry and 'combinations' in entry  # doctest: +SKIP
        True
    """
    guard = cg.guarded_accept(arr, arm, ctx, base_result)
    y, pred = ctx["y"], arr.argmax(1)
    cm = np.bincount(y * cg.K + pred, minlength=cg.K * cg.K).reshape(cg.K, cg.K)
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    per_class = {cg.CLASSES[i]: float(recall[i]) for i in range(cg.K)}
    cands = sc.load_candidates()
    cands[arm] = cg.normz(arr)
    combos = {
        "standalone_in_base": [arm],
        "pb115_new": ["pb115", arm],
        "pb115_e2_new": ["pb115", "e2", arm],
        "pb115_e2_p2x_new": ["pb115", "e2", "p2x_g1", arm],
        "full_new": ["pb115", "lo", "lg", "e2", "p2x_g1", arm],
    }
    report: dict[str, Any] = {
        "arm": arm,
        "guard": guard,
        "full_oof_accuracy": float(cm.diagonal().sum() / cm.sum()),
        "full_oof_balanced_accuracy": float(recall.mean()),
        "per_class_recall": per_class,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in r323.SEED_BLOCKS.items()},
        "combinations": {},
    }
    for label, names in combos.items():
        z = dict(base)
        for name in names:
            z[name] = cands[name]
        W = r257.crossfit_weights(z, ctx, fit_rows=None)
        entry: dict[str, Any] = {
            "signals": names,
            "blocks": {
                b: r323.block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))
                for b, seeds in r323.SEED_BLOCKS.items()
            },
        }
        outer: dict[str, Any] = {}
        for fold in r323.OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            Wo = r257.crossfit_weights(z, ctx, fit_rows)
            outer[fold] = {
                b: r246.k2_score_on_rows(Wo, ctx, rows, seed_offset=off, n_draws=16)
                for b, off in r323.OUTER_BLOCKS.items()
            }
        entry["outer"] = outer
        for b in r323.OUTER_BLOCKS:
            vals = [outer[f][b] for f in r323.OUTER_FOLDS]
            entry[f"outer_{b}"] = {
                "mean": float(np.mean(vals)),
                "npass_4": int(sum(v >= r323.PASS_BAR for v in vals)),
            }
        n_ge = int(sum(entry["blocks"][b]["mean"] >= r323.PASS_BAR for b in r323.SEED_BLOCKS))
        n_out = int(sum(entry[f"outer_{b}"]["npass_4"] >= 3 for b in r323.OUTER_BLOCKS))
        entry.update(
            {
                "blocks_ge_bar": n_ge,
                "outer_blocks_ge3of4": n_out,
                "stable": bool(n_ge >= 4 and n_out >= 2),
            }
        )
        report["combinations"][label] = entry
        print(
            f"  {arm:14s} {label:20s} canon={entry['blocks']['canonical_0_15']['mean']:.6f} "
            f"fresh8k={entry['blocks']['fresh_8000_8015']['mean']:.6f} "
            f"fresh16k={entry['blocks']['fresh_16000_16015']['mean']:.6f} "
            f"outer8k={entry['outer_fresh_8000_8015']['mean']:.6f}"
            f"({entry['outer_fresh_8000_8015']['npass_4']}/4) "
            f"stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["combinations"].items() if v["stable"]]
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI: guard/stability-score all arms and persist the atomic report.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 on REF drift or data error.

    Examples::

        >>> main(['--arms', 'stage1_only'])  # doctest: +SKIP
        0
        >>> main(['--help'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oof-dir", type=Path, default=OUT)
    ap.add_argument("--prefix", default="", help="filename prefix, e.g. '410_'")
    ap.add_argument("--out", type=Path, default=OUT / "410_novel_pool_gate_meta.json")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = ap.parse_args(argv)
    t0 = time.time()

    r323 = load_mod("r323_411", "323_fresh_stable_gate.py")
    r257 = load_mod("r257_411", "257_pb115_inferred_groups.py")
    r246 = load_mod("r246_411", "246_candidate_multisplit.py")
    sc = load_mod("sc_411", "250_signal_combo.py")

    ctx = cg.context()
    base_result = cg.baseline(ctx)
    ref = float(base_result["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        print(f"ERROR: REF drift {ref} != {REF}", file=sys.stderr)
        return 2
    print(f"REF reproduced exactly: {ref:.16f}", flush=True)
    base = cg.base_z(ctx)

    arms: dict[str, Any] = {}
    for arm in args.arms:
        path = args.oof_dir / f"{args.prefix}{arm}_oof.npy"
        arr = np.load(path)
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            print(f"ERROR: bad OOF {path}: {arr.shape}", file=sys.stderr)
            return 2
        meta_path = args.oof_dir / f"{args.prefix}{arm}_train_meta.json"
        train_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        print(f"ARM {arm}: guard + stability ...", flush=True)
        entry = evaluate_arm(arm, arr, ctx, base_result, base, r323, r257, r246, sc)
        entry["train_meta"] = train_meta
        arms[arm] = entry
        g = entry["guard"]
        print(
            f"  GUARD {arm}: outer0={g['outer0']:.6f} corr={g['corr']:.6f} "
            f"gate={g['gate']:.9f} gain={g['gain']:+.9f} "
            f"F1/F2/F3={g['F1']}/{g['F2']}/{g['F3']} winners={entry['winners']}",
            flush=True,
        )

    control = arms.get("no_new_pool", {}).get("guard", {})
    verdict = {
        "ref": REF,
        "ledger_baseline_cv": LEDGER_BASELINE_CV,
        "any_arm_all_guards_pass": any(a["guard"]["all_guards_pass"] for a in arms.values()),
        "any_stable_winner_at_0_765": any(a["winners"] for a in arms.values()),
        "stage1_delta_vs_control": (
            arms["stage1_only"]["guard"]["gate"] - control["gate"]
            if "stage1_only" in arms and control
            else None
        ),
        "newauth_delta_vs_stage1": (
            arms["plus_newauth"]["guard"]["gate"] - arms["stage1_only"]["guard"]["gate"]
            if "plus_newauth" in arms and "stage1_only" in arms
            else None
        ),
    }
    verdict["honest_pass"] = bool(
        verdict["any_arm_all_guards_pass"] and verdict["any_stable_winner_at_0_765"]
    )
    report: dict[str, Any] = {
        "protocol": "predeclared_3_arms_foldheld_tfidf_linearSVC_canonical_gate_k2_5seed_blocks_outer1_4",
        "note": (
            "No tuning on outer0/eval folds, no test data, no GPU locally, no Kaggle writes. "
            "Exact canonical cross-fitted TS-pinned Nelder-Mead weights; 16 k=2 draws per fold; "
            "outer1-4 weights fitted strictly outside the evaluated fold."
        ),
        "pass_bar": r323.PASS_BAR,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in r323.SEED_BLOCKS.items()},
        "outer_folds": list(r323.OUTER_FOLDS),
        "arms": arms,
        "verdict": verdict,
        "class_skew_caveat": (
            "The 103,369 novel rows are heavily class-skewed (e.g. qwen3.8-max 346, "
            "gemini-3.6-flash 784, kimi-k3 772, gpt-5.5 951, glm-5.3 2,308 vs "
            "claude/gpt-5.6 families ~8-10k each). class_weight='balanced' upweights "
            "tiny classes, so per-class OOF recall for rare classes is noisy; per-class "
            "recall/BA are reported alongside the aggregate. Protocol unchanged."
        ),
        "novel_by_class": json.loads((OUT / "novelpool_build_meta.json").read_text())[
            "novel_by_class"
        ]
        if (OUT / "novelpool_build_meta.json").exists()
        else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(args.out, report)
    print(f"VERDICT={verdict} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
