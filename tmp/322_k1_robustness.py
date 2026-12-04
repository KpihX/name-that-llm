#!/usr/bin/env python3
"""Focused multi-seed robustness test of the deployment-matched k=1 argmax gate.

§59 found a single promising deployment-matched result: k=1 argmax on the §45
full combo (pb115+lo+lg+e2+p2x_g1+hgb_l15+famspec) reached prompt-disjoint
outer1-4 mean 0.768922 (3/4 folds >= 0.765, min 0.758230) on the untouched
FRESH 8000-8015 block, yet its in-fold FRESH estimate was only 0.756975.
The hidden test holds 1-3 passages per unseen prompt, so k=1 is a real
deployment regime. This script decides whether that result is stable or a
fold/seed-block fluke.

Pre-declared (nothing tuned, no seed chosen after seeing results):
  * decoder: k=1 PLAIN ARGMAX only (one passage per prompt group).
  * five signal sets: base12, pb115, sect45_full, glm_combo (§50/§59 alpha 0.50),
    sect60_c4 (§60 C4 = full hgb_l15+famspec template + GLM alpha 0.60).
  * five 16-draw seed blocks: canonical 0-15 plus untouched FRESH 8000-8015,
    16000-16015, 24000-24015, 32000-32015.
  * in-fold (5 utkarsh folds, fold-wise sampling) on every block, plus
    prompt-disjoint outer1-4 with weights fit outside each evaluated fold,
    on every block (the verdict uses the four FRESH outer blocks).

Weights are the exact cross-fitted TS-pinned (0.45) 4-restart Nelder-Mead fit
of ``scripts/canonical_gate.py``: ``tmp/257.crossfit_weights`` (identical to
``tmp/246.fit_weights`` and to the fitting half of ``cg.gate_nm``). The k=1
sampler is ``tmp/321.sample_k``; at k=2 it is asserted bit-identical to
``cg.sample``. No test data, no GPU/xssh, no push/submit, no ledger/nbs change.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/322_k1_robustness.py \
      --out assets/outputs/k1_robustness_meta.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

REF = 0.7436545527933395
PASS_BAR = 0.765
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")
SEED_BLOCKS: dict[str, list[int]] = {
    "canonical_0_15": list(range(16)),
    "fresh_8000_8015": list(range(8000, 8016)),
    "fresh_16000_16015": list(range(16000, 16016)),
    "fresh_24000_24015": list(range(24000, 24016)),
    "fresh_32000_32015": list(range(32000, 32016)),
}
FRESH_BLOCKS = tuple(k for k in SEED_BLOCKS if k.startswith("fresh_"))

# Exact §59 reproduction targets (sect45_full k1 argmax, seeds 8000-8015).
SEC59_INFOLD_CANON = 0.7636813289685532
SEC59_INFOLD_FRESH = 0.7569748064289819
SEC59_OUTER8K_MEAN = 0.7689224225347191
SEC59_OUTER8K_PER_FOLD = {
    "outer1": 0.7663697630494506,
    "outer2": 0.7722398358381815,
    "outer3": 0.7582300195719314,
    "outer4": 0.7788500716793127,
}


def _load(alias: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {filename}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m321 = _load("sweep321_for_322", "321_k3_decoder_sweep.py")
m257 = _load("inferred257_for_322", "257_pb115_inferred_groups.py")


def atomic_write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_signal_sets() -> dict[str, dict[str, np.ndarray]]:
    """The four §59 sets plus §60 C4 (full template + GLM alpha 0.60)."""
    sets = m321.build_signal_sets()
    c4 = dict(sets["sect45_full"])
    # Appended last: same signal order as §60's C4 = FULL_NO_GLM + ['glm'].
    c4["glm60"] = cg.normz(np.load(OUT / "glm_marginal_0.60_oof.npy"))
    sets["sect60_c4"] = c4
    return sets


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "k1_robustness_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    baseline = cg.baseline(ctx)
    ref = float(baseline["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref} != {REF}")
    print(f"REF reproduced: {ref:.16f}", flush=True)

    # Bit-exact sampler check at k=2 (the k=1 path shares the group/RNG protocol).
    gs = m321.k_groups(np.arange(ctx["N"]), ctx, 2)
    for sd in SEED_BLOCKS["canonical_0_15"]:
        if not np.array_equal(
            m321.sample_k(gs, sd, 2), cg.sample(cg.k2_groups(np.arange(ctx["N"]), ctx), sd)
        ):
            raise RuntimeError(f"k=2 sampler mismatch at seed {sd}")

    sets = build_signal_sets()
    report: dict[str, Any] = {
        "protocol": "predeclared_k1_argmax_multi_seed_block_infold_and_prompt_disjoint_outer",
        "note": "k=1 argmax only; weights are exact canonical_gate cross-fitted TS-pinned "
        "NM fits (tmp/257.crossfit_weights == tmp/246.fit_weights); tmp/321 sampler. "
        "No tuning, no seed selection, no test data, no push/submit.",
        "baseline_ref": REF,
        "baseline_reproduced": ref,
        "pass_bar": PASS_BAR,
        "decoder": "k=1 plain argmax (one sampled passage per oracle prompt group)",
        "seed_blocks": {k: [v[0], v[-1]] for k, v in SEED_BLOCKS.items()},
        "fresh_blocks": list(FRESH_BLOCKS),
        "outer_folds": list(OUTER_FOLDS),
        "signal_sets": {k: list(v.keys())[12:] for k, v in sets.items()},
        "signal_sets_full": {k: list(v.keys()) for k, v in sets.items()},
        "sec59_reproduction": {},
        "results": {},
    }

    for label, Z in sets.items():
        W = m257.crossfit_weights(Z, ctx, fit_rows=None)
        # (a) in-fold, all five seed blocks.
        in_fold: dict[str, Any] = {}
        for block, seeds in SEED_BLOCKS.items():
            r = m321.score_in_fold_k(W, ctx, 1, seeds, "argmax")
            in_fold[block] = {
                "mean": r["mean"],
                "std": r["std"],
                "n_draws": r["n_draws"],
                "per_fold": r["per_fold"],
            }
        # (b) prompt-disjoint outer1-4 on every block; weights fit outside the fold.
        outer: dict[str, Any] = {}
        for fold in OUTER_FOLDS:
            rows = m321.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            W_out = m257.crossfit_weights(Z, ctx, fit_rows)
            f: dict[str, Any] = {"n_rows": int(len(rows))}
            for block, seeds in SEED_BLOCKS.items():
                r = m321.score_from_w_k(W_out, ctx, rows, 1, seeds, "argmax")
                f[block] = {
                    "mean": r["mean"],
                    "std": r["std"],
                    "n_draws": r["n_draws"],
                    "per_seed": r["per_seed"],
                }
            outer[fold] = f
        block_summary: dict[str, Any] = {}
        for block in SEED_BLOCKS:
            vals = [outer[n][block]["mean"] for n in OUTER_FOLDS]
            block_summary[block] = {
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "n_ge_0765": int(sum(v >= PASS_BAR for v in vals)),
                "per_fold": {n: vals[i] for i, n in enumerate(OUTER_FOLDS)},
            }
        n_ge_5 = int(sum(in_fold[b]["mean"] >= PASS_BAR for b in SEED_BLOCKS))
        n_ge_fresh4 = int(sum(in_fold[b]["mean"] >= PASS_BAR for b in FRESH_BLOCKS))
        outer_ge3_per_fresh = int(sum(block_summary[b]["n_ge_0765"] >= 3 for b in FRESH_BLOCKS))
        outer_mean_ge_per_fresh = int(
            sum(block_summary[b]["mean"] >= PASS_BAR for b in FRESH_BLOCKS)
        )
        report["results"][label] = {
            "signals": list(Z.keys())[12:],
            "in_fold": in_fold,
            "outer": outer,
            "outer_block_summary": block_summary,
            "in_fold_n_ge_0765_of_5": n_ge_5,
            "in_fold_n_ge_0765_of_4_fresh": n_ge_fresh4,
            "outer_fresh_blocks_with_ge3_of_4": outer_ge3_per_fresh,
            "outer_fresh_blocks_with_mean_ge_0765": outer_mean_ge_per_fresh,
            # Primary verdict: >=4 of the 5 blocks AND >=3/4 outer folds on >=2 fresh blocks.
            "holds_4of5_and_ge3outer_2fresh": bool(n_ge_5 >= 4 and outer_ge3_per_fresh >= 2),
            # Stricter: all 4 fresh in-fold blocks (canonical excluded).
            "holds_all4fresh_and_ge3outer_2fresh": bool(
                n_ge_fresh4 == 4 and outer_ge3_per_fresh >= 2
            ),
        }
        e = report["results"][label]
        print(
            f"{label:12s} in-fold: "
            + " ".join(f"{b.split('_')[1]}={in_fold[b]['mean']:.6f}" for b in SEED_BLOCKS)
            + f" | outer8k={block_summary['fresh_8000_8015']['mean']:.6f}"
            f"({block_summary['fresh_8000_8015']['n_ge_0765']}/4)"
            f" outer32k={block_summary['fresh_32000_32015']['mean']:.6f}"
            f"({block_summary['fresh_32000_32015']['n_ge_0765']}/4)"
            f" holds={e['holds_4of5_and_ge3outer_2fresh']}",
            flush=True,
        )
        atomic_write(args.out, report)

    # §59 reproduction assertions (sect45_full k1 argmax, seeds 8000-8015).
    sec = report["results"]["sect45_full"]
    rep = {
        "in_fold_canonical_0_15": sec["in_fold"]["canonical_0_15"]["mean"],
        "in_fold_fresh_8000_8015": sec["in_fold"]["fresh_8000_8015"]["mean"],
        "outer_fresh_8000_mean": sec["outer_block_summary"]["fresh_8000_8015"]["mean"],
        "outer_fresh_8000_per_fold": sec["outer_block_summary"]["fresh_8000_8015"]["per_fold"],
        "in_fold_canonical_matches_sec59": abs(
            sec["in_fold"]["canonical_0_15"]["mean"] - SEC59_INFOLD_CANON
        )
        < 1e-9,
        "in_fold_fresh_matches_sec59": abs(
            sec["in_fold"]["fresh_8000_8015"]["mean"] - SEC59_INFOLD_FRESH
        )
        < 1e-9,
        "outer_mean_matches_sec59": abs(
            sec["outer_block_summary"]["fresh_8000_8015"]["mean"] - SEC59_OUTER8K_MEAN
        )
        < 1e-9,
        "outer_per_fold_matches_sec59": all(
            abs(sec["outer_block_summary"]["fresh_8000_8015"]["per_fold"][n] - v) < 1e-9
            for n, v in SEC59_OUTER8K_PER_FOLD.items()
        ),
    }
    report["sec59_reproduction"] = rep
    if not all(rep[k] for k in rep if k.endswith("_matches_sec59")):
        raise RuntimeError(f"§59 reproduction failed: {rep}")

    winners_4of5 = [k for k, v in report["results"].items() if v["holds_4of5_and_ge3outer_2fresh"]]
    winners_all4fresh = [
        k for k, v in report["results"].items() if v["holds_all4fresh_and_ge3outer_2fresh"]
    ]
    report["verdict"] = {
        "primary_winners_ge4of5_infold_and_ge3outer_2fresh": winners_4of5,
        "strict_winners_all4fresh_infold_and_ge3outer_2fresh": winners_all4fresh,
        "any_k1_signal_holds": bool(winners_4of5),
        "primary_rule": "in-fold mean >= 0.765 on >=4 of 5 seed blocks AND >=3/4 prompt-disjoint "
        "outer folds >= 0.765 on >=2 independent FRESH blocks",
        "strict_rule": "in-fold mean >= 0.765 on all 4 FRESH blocks AND >=3/4 outer folds on >=2 FRESH blocks",
        "note": "k=1 uses oracle prompt groups and samples one passage per group; this upper-bounds "
        "text-inferred grouping (§47). No tuning, no promotion, no submit.",
    }
    report["elapsed_s"] = float(time.time() - t0)
    atomic_write(args.out, report)
    print(f"saved {args.out} in {report['elapsed_s']:.1f}s", flush=True)
    print(json.dumps(report["verdict"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
