#!/usr/bin/env python3
"""Fresh-seed / prompt-disjoint stack test: GLM marginal x PB115 alt heads.

Hypothesis: the GLM marginal log-odds (§50, alpha 0.60: F3 +0.013198,
corr 0.213763) and the PB115 alternative heads hgb_l15 / famspec (§45:
F3 +0.012350 / +0.015629, corr 0.339799 / 0.101067) each pass the blocking
guards independently and are orthogonal, but their COMBINATION has only ever
been scored on canonical seeds 0-15. This script pre-declares SIX combos and
re-scores each with the exact ``canonical_gate.gate_nm`` cross-fitted weights on
the canonical block, two never-touched fresh seed blocks (8000-8015, 16000-16015),
and the four prompt-disjoint outer folds outer1-4 (weights fit outside the
evaluated fold). Nothing is tuned, no outer0 tuning, no weight selection on an
evaluated fold.

Reuse (no duplicate implementations):

* ``tmp/250_signal_combo.py:load_candidates`` for the §39 candidate signals;
* ``tmp/308_pb115_alt_heads_combos.py:load_heads`` for hgb_l15 / famspec;
* ``tmp/257_pb115_inferred_groups.py:crossfit_weights`` + ``score_canonical``
  (bit-identical to ``gate_nm`` fitting / ``score_from_w`` for oracle groups);
* ``tmp/246_candidate_multisplit.py:outer_rows`` + ``k2_score_on_rows``.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/314_glm_alt_stack.py \
      --out assets/outputs/glm_alt_stack_meta.json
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
PASS = 0.765
# The brief's GLM signal is §50 alpha 0.60 (F3 +0.0132, corr 0.21).
GLM_ALPHA = "0.60"
SEED_BLOCKS: dict[str, list[int]] = {
    "canonical_0_15": list(range(16)),
    "fresh_8000_8015": list(range(8000, 8016)),
    "fresh_16000_16015": list(range(16000, 16016)),
}
FRESH_BLOCKS = ("fresh_8000_8015", "fresh_16000_16015")
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")

# Fixed global signal order (used to build each Z dict). C3/C4 preserve the §45
# ``T3+hgb_l15+famspec`` order so that combo reproduces its in-fold reference.
SIGNAL_ORDER = (
    "pb115",
    "lo",
    "lg",
    "e2",
    "p2x_g1",
    "q8n_plain",
    "hgb_l15",
    "famspec",
    "glm",
)
CORE = ["pb115", "hgb_l15", "famspec"]
FULL_NO_GLM = ["pb115", "lo", "lg", "e2", "p2x_g1", "hgb_l15", "famspec"]
Q8N_NO_GLM = ["pb115", "q8n_plain", "hgb_l15", "famspec"]

# Pre-declared six combos: (label, signals, expected canonical reference, provenance).
# Reference for C3 is §45 best-in-fold; others have no prior published value.
COMBOS: tuple[tuple[str, list[str], float | None, str], ...] = (
    ("C1_core_noG", CORE, None, "base12+pb115+hgb_l15+famspec"),
    ("C2_core_glm", CORE + ["glm"], None, "C1+glm0.60"),
    (
        "C3_full_noG",
        FULL_NO_GLM,
        0.779639070442992,
        "base12+pb115+hgb_l15+famspec+lo+lg+e2+p2x_g1 = §45 best",
    ),
    ("C4_full_glm", FULL_NO_GLM + ["glm"], None, "C3+glm0.60"),
    ("C5_q8n_noG", Q8N_NO_GLM, None, "C1+q8n_plain"),
    ("C6_q8n_glm", Q8N_NO_GLM + ["glm"], None, "C5+glm0.60"),
)
NO_GLM_LABELS = ("C1_core_noG", "C3_full_noG", "C5_q8n_noG")
PAIRED = {
    "C2_core_glm": "C1_core_noG",
    "C4_full_glm": "C3_full_noG",
    "C6_q8n_glm": "C5_q8n_noG",
}


def _load(alias: str, filename: str) -> Any:
    """Load a numbered tmp/ experiment module under a stable alias."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_z(
    base: dict[str, np.ndarray], cands: dict[str, np.ndarray], names: list[str]
) -> dict[str, np.ndarray]:
    """Assemble the exact z-scored signal dict a ``gate_nm`` call would see."""
    z = dict(base)
    for name in SIGNAL_ORDER:
        if name in names:
            z[name] = cands[name]
    return z


def block_summary(res: dict[str, Any]) -> dict[str, Any]:
    """Summarise a per-fold score_canonical result with the pass count."""
    return {
        "mean": res["mean"],
        "per_fold": res["per_fold"],
        "npass_folds": int(sum(v >= PASS for v in res["per_fold"].values())),
        "pass_mean": bool(res["mean"] >= PASS),
    }


def main(argv: list[str] | None = None) -> int:
    """Score all six pre-declared combos on fresh seeds and prompt-disjoint folds."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "glm_alt_stack_meta.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    sc = _load("signal_combo_314", "250_signal_combo.py")
    heads = _load("alt_heads_314", "308_pb115_alt_heads_combos.py")
    r257 = _load("inferred_257_for_314", "257_pb115_inferred_groups.py")
    r246 = _load("multisplit_246_for_314", "246_candidate_multisplit.py")

    ctx = cg.context()
    baseline = cg.baseline(ctx)  # asserts REF 0.7436545527933395, fails loudly on drift
    assert abs(baseline["baseline_nm"] - REF) < 1e-12
    base, cands = cg.base_z(ctx), sc.load_candidates()
    cands.update(heads.load_heads())  # type: ignore[attr-defined]
    cands["glm"] = cg.normz(np.load(OUT / f"glm_marginal_{GLM_ALPHA}_oof.npy"))

    # Shared base-only outer control (fresh 8000), computed once.
    base_outer: dict[str, Any] = {}
    for fold in OUTER_FOLDS:
        rows = r246.outer_rows(ctx, fold)
        base_outer[fold] = r246.score_outer(base, ctx, rows, None)["base"]

    report: dict[str, Any] = {
        "protocol": "exact_gate_nm_crossfit_weights_k2_oracle_groups_fresh_seeds_and_outer",
        "baseline_ref": REF,
        "baseline_reproduced": baseline["baseline_nm"],
        "pass_bar": PASS,
        "glm_alpha": GLM_ALPHA,
        "glm_guard": json.loads(
            (OUT / f"canonical_gate_glm_marginal_{GLM_ALPHA}.json").read_text()
        )["guard"],
        "seed_blocks": {k: [v[0], v[-1]] for k, v in SEED_BLOCKS.items()},
        "outer_folds": list(OUTER_FOLDS),
        "base_outer_fresh_8000": base_outer,
        "combinations": {},
    }

    for label, names, expected, provenance in COMBOS:
        z = build_z(base, cands, names)
        entry: dict[str, Any] = {
            "signals": names,
            "provenance": provenance,
            "expected_canonical_reference": expected,
        }

        # (a) Exact gate_nm weights, scored on all three seed blocks.
        W = r257.crossfit_weights(z, ctx)
        for block, seeds in SEED_BLOCKS.items():
            res = r257.score_canonical(W, ctx, ctx["groups"], seeds)
            entry[block] = block_summary(res)
            if block == "canonical_0_15":
                gate, _ = cg.gate_nm(z, ctx)
                entry["gate_nm_abs_diff"] = abs(gate - res["mean"])
                assert abs(gate - res["mean"]) < 1e-9, (label, gate, res["mean"])
                if expected is not None:
                    assert abs(res["mean"] - expected) < 1e-9, (label, res["mean"], expected)

        # (b) Prompt-disjoint outer1-4, weights fit on the other four folds.
        outer: dict[str, Any] = {}
        for fold in OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            W_out = r257.crossfit_weights(z, ctx, fit_rows)
            s8 = r246.k2_score_on_rows(W_out, ctx, rows, seed_offset=8000, n_draws=16)
            s16 = r246.k2_score_on_rows(W_out, ctx, rows, seed_offset=16000, n_draws=16)
            outer[fold] = {
                "n_rows": int(len(rows)),
                "fresh_8000": s8,
                "fresh_16000": s16,
                "npass_8000": bool(s8 >= PASS),
                "npass_16000": bool(s16 >= PASS),
            }
        entry["outer_folds"] = outer
        for block, key, npass_key in (
            ("fresh_8000_8015", "fresh_8000", "npass_8000"),
            ("fresh_16000_16015", "fresh_16000", "npass_16000"),
        ):
            scores = [v[key] for v in outer.values()]
            entry[f"outer_{block}"] = {
                "mean": float(np.mean(scores)),
                "min": float(np.min(scores)),
                "npass_4": int(sum(v[npass_key] for v in outer.values())),
                "per_fold": {f: v[key] for f, v in outer.items()},
            }
        entry["holds_fresh_and_outer"] = bool(
            all(entry[b]["pass_mean"] for b in FRESH_BLOCKS)
            and all(entry[f"outer_{b}"]["npass_4"] >= 3 for b in FRESH_BLOCKS)
        )
        report["combinations"][label] = entry
        c = entry["canonical_0_15"]["mean"]
        f8 = entry["fresh_8000_8015"]["mean"]
        f16 = entry["fresh_16000_16015"]["mean"]
        o8 = entry["outer_fresh_8000_8015"]
        o16 = entry["outer_fresh_16000_16015"]
        print(
            f"{label:14s} canon={c:.9f} fresh8k={f8:.9f} fresh16k={f16:.9f} "
            f"outer8k={o8['mean']:.9f}({o8['npass_4']}/4) "
            f"outer16k={o16['mean']:.9f}({o16['npass_4']}/4) "
            f"holds={entry['holds_fresh_and_outer']}",
            flush=True,
        )

    # Best no-GLM control by canonical mean, plus paired GLM-minus-noGLM deltas.
    best_no_glm = max(
        NO_GLM_LABELS, key=lambda k: report["combinations"][k]["canonical_0_15"]["mean"]
    )
    report["best_no_glm_control"] = best_no_glm
    for label, entry in report["combinations"].items():
        deltas: dict[str, float] = {}
        for block in SEED_BLOCKS:
            deltas[block] = (
                entry[block]["mean"] - report["combinations"][best_no_glm][block]["mean"]
            )
        for block in FRESH_BLOCKS:
            ob = f"outer_{block}"
            deltas[ob] = entry[ob]["mean"] - report["combinations"][best_no_glm][ob]["mean"]
        entry["delta_vs_best_no_glm_control"] = deltas
        if label in PAIRED:
            ctrl = report["combinations"][PAIRED[label]]
            entry["paired_delta_vs_no_glm"] = {
                block: entry[block]["mean"] - ctrl[block]["mean"] for block in SEED_BLOCKS
            }
            for block in FRESH_BLOCKS:
                ob = f"outer_{block}"
                entry["paired_delta_vs_no_glm"][ob] = entry[ob]["mean"] - ctrl[ob]["mean"]

    winners = [k for k, v in report["combinations"].items() if v["holds_fresh_and_outer"]]
    outer3 = [
        k
        for k, v in report["combinations"].items()
        if all(v[f"outer_{b}"]["npass_4"] >= 3 for b in FRESH_BLOCKS)
    ]
    report["verdict"] = {
        "winners_all_fresh_and_outer": winners,
        "any_combo_holds": bool(winners),
        "combos_with_ge3_of_4_outer_both_blocks": outer3,
        "all_infold_fresh_means": {
            k: v["fresh_8000_8015"]["mean"] for k, v in report["combinations"].items()
        },
        "statement": (
            "at least one pre-declared GLM x alt-head combo survives fresh seeds and prompt-disjoint outer folds"
            if winners
            else "no pre-declared combo is stable at >=0.765 on fresh seeds and >=3/4 outer folds"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"verdict: {report['verdict']['statement']}", flush=True)
    print(f"meta -> {args.out}  ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
