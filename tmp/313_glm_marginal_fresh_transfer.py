#!/usr/bin/env python3
"""Decisive fresh-seed / prompt-disjoint validation of the §50 GLM-marginal combos.

The §50 headline (0.7794527606760296) was measured on the canonical k=2 seed
block 0-15. §47 proved that untouched seed blocks lower earlier PB115 bests by
~0.018-0.026. This script re-scores the pre-declared §50 combos with the EXACT
``canonical_gate.gate_nm`` cross-fitted weights on three seed blocks and with
weights fit outside each prompt-disjoint outer fold, using fresh seeds only.

Reuse (no duplicate implementations):

* ``tmp/250_signal_combo.py:load_candidates`` for the §39 candidate signals;
* ``tmp/257_pb115_inferred_groups.py:crossfit_weights`` (bit-identical to the
  fitting half of ``gate_nm``) and ``score_canonical`` (bit-identical to its
  ``score_from_w`` for oracle groups / seeds 0-15);
* ``tmp/246_candidate_multisplit.py:score_outer`` (fresh 8000+ scorer with
  weights fit outside the fold) and ``k2_score_on_rows`` (16000+ block).

Nothing is tuned, no weights are changed, no ledger/notebook is touched.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/313_glm_marginal_fresh_transfer.py \
      --out assets/outputs/glm_marginal_fresh_transfer_meta.json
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
# Pre-declared seed blocks: the canonical one and two never-touched fresh ones.
SEED_BLOCKS: dict[str, list[int]] = {
    "canonical_0_15": list(range(16)),
    "fresh_8000_8015": list(range(8000, 8016)),
    "fresh_16000_16015": list(range(16000, 16016)),
}
FRESH_BLOCKS = ("fresh_8000_8015", "fresh_16000_16015")
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")

FULL = ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"]
CONFIRMED = ["pb115", "e2", "p2x_g1", "q8n_plain", "glm"]
NO_GLM_FULL = ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"]
NO_GLM_CONFIRMED = ["pb115", "e2", "p2x_g1", "q8n_plain"]

# (label, alpha, candidate names, §50/§39 in-fold reference, provenance)
# NOTE: the brief labels 0.779453 "alpha0.60"; §50 and the combo meta assign
# that value to alpha 0.50. Both alphas are scored so the claim is covered.
COMBOS: tuple[tuple[str, str, list[str], float, str], ...] = (
    ("alpha0.50_full_q8n", "0.50", FULL, 0.7794527606760296, "section50_headline"),
    ("alpha0.60_full_q8n", "0.60", FULL, 0.7784704111389927, "brief_nominal_label"),
    ("alpha0.30_confirmed_q8n", "0.30", CONFIRMED, 0.7767735773128696, "section50_confirmed"),
    ("base12", None, [], REF, "canonical_ref_control"),
    ("pb115", "0.00", ["pb115"], 0.7501685093597624, "pb115_control"),
    ("no_glm_full_q8n", None, NO_GLM_FULL, 0.768610197667, "section39_bar_control"),
    ("alpha0.00_full_q8n", "0.00", NO_GLM_FULL + ["glm"], 0.7749500953159041, "glm_off_control"),
    ("no_glm_confirmed_q8n", None, NO_GLM_CONFIRMED, 0.765449683, "section39_confirmed_control"),
)

# §47 fresh-8000 in-fold oracle values for the controls (independent cross-check).
SECTION47_FRESH_8000 = {
    "base12": 0.725711098,
    "pb115": 0.729041596,
    "no_glm_confirmed_q8n": 0.743002026,
    "no_glm_full_q8n": 0.742740778,
}


def _load(alias: str, filename: str) -> Any:
    """Load a numbered tmp/ experiment module under a stable alias."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_z(
    base: dict[str, np.ndarray], cands: dict[str, np.ndarray], alpha: str | None, names: list[str]
) -> dict[str, np.ndarray]:
    """Assemble the exact z-scored signal dict a ``gate_nm`` call would see."""
    z = dict(base)
    if alpha is not None:
        cands["glm"] = cg.normz(np.load(OUT / f"glm_marginal_{alpha}_oof.npy"))
    for name in names:
        z[name] = cands[name]
    return z


def main(argv: list[str] | None = None) -> int:
    """Score all pre-declared combos on fresh seed blocks and outer folds."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "glm_marginal_fresh_transfer_meta.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    sc = _load("signal_combo_313", "250_signal_combo.py")
    r257 = _load("inferred_257_for_313", "257_pb115_inferred_groups.py")
    r246 = _load("multisplit_246_for_313", "246_candidate_multisplit.py")

    ctx = cg.context()
    baseline = cg.baseline(ctx)  # asserts REF 0.7436545527933395, fails loudly on drift
    assert abs(baseline["baseline_nm"] - REF) < 1e-12
    base, cands = cg.base_z(ctx), sc.load_candidates()
    combo_meta = json.loads((OUT / "glm_marginal_combo_meta.json").read_text())["combos"]

    report: dict[str, Any] = {
        "protocol": "exact_gate_nm_crossfit_weights_k2_oracle_groups_fresh_seeds",
        "baseline_ref": REF,
        "baseline_reproduced": baseline["baseline_nm"],
        "pass_bar": PASS,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in SEED_BLOCKS.items()},
        "outer_folds": list(OUTER_FOLDS),
        "brief_label_correction": (
            "The brief attributes 0.779453 to alpha0.60; §50 and "
            "glm_marginal_combo_meta.json assign it to alpha0.50 "
            "(alpha0.60 full+q8n = 0.7784704111389927). Both are scored."
        ),
        "combinations": {},
    }

    for label, alpha, names, section50, provenance in COMBOS:
        z = build_z(base, cands, alpha, names)
        extra = [cands[n] for n in names]
        entry: dict[str, Any] = {
            "alpha": alpha,
            "signals": names,
            "provenance": provenance,
            "section50_or_section39_reference": section50,
        }

        # (a) Exact gate_nm weights (fit_rows=None), scored on all three seed blocks.
        W = r257.crossfit_weights(z, ctx)
        for block, seeds in SEED_BLOCKS.items():
            res = r257.score_canonical(W, ctx, ctx["groups"], seeds)
            entry[block] = res
            delta = res["mean"] - section50
            entry[f"delta_{block}_vs_reference"] = delta
            entry[f"pass_{block}"] = bool(res["mean"] >= PASS)
            if block == "canonical_0_15":
                # The §50/§39 in-fold numbers must reproduce bit-exactly.
                assert abs(res["mean"] - section50) < 1e-6, (
                    label,
                    res["mean"],
                    section50,
                )
            if block == "fresh_8000_8015" and label in SECTION47_FRESH_8000:
                assert abs(res["mean"] - SECTION47_FRESH_8000[label]) < 1e-6, (
                    label,
                    res["mean"],
                    SECTION47_FRESH_8000[label],
                )
        if provenance in {
            "section50_headline",
            "section50_confirmed",
            "brief_nominal_label",
            "glm_off_control",
        }:
            key = "alpha" + alpha + "__" + "+".join(n if n != "q8n_plain" else "q8n" for n in names)
            assert abs(entry["canonical_0_15"]["mean"] - combo_meta[key]["gate"]) < 1e-9, key

        # (b/c) Prompt-disjoint outer1-4, weights fit on the other four folds.
        # 8000 block: reuse tmp/246 score_outer verbatim (returns base/candidate/npass).
        # 16000 block: same fit rows, tmp/246 k2_score_on_rows with fresh seeds.
        outer: dict[str, Any] = {}
        for fold in OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            so = r246.score_outer(base, ctx, rows, extra or None)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            W_out = r257.crossfit_weights(z, ctx, fit_rows)
            s16 = r246.k2_score_on_rows(W_out, ctx, rows, seed_offset=16000, n_draws=16)
            # base12 is its own control: score_outer returns candidate=None.
            c8 = so["candidate"] if so["candidate"] is not None else so["base"]
            outer[fold] = {
                "n_rows": int(len(rows)),
                "base_8000": so["base"],
                "candidate_8000": c8,
                "npass_8000": bool(c8 >= PASS),
                "candidate_16000": s16,
                "npass_16000": bool(s16 >= PASS),
            }
        entry["outer_folds"] = outer
        for block, key, npass_key in (
            ("fresh_8000_8015", "candidate_8000", "npass_8000"),
            ("fresh_16000_16015", "candidate_16000", "npass_16000"),
        ):
            scores = [v[key] for v in outer.values()]
            entry[f"outer_{block}"] = {
                "mean": float(np.mean(scores)),
                "min": float(np.min(scores)),
                "npass": int(sum(v[npass_key] for v in outer.values())),
                "per_fold": {f: v[key] for f, v in outer.items()},
                "delta_vs_reference": float(np.mean(scores) - section50),
            }

        entry["holds_fresh_and_outer"] = bool(
            all(entry[f"pass_{b}"] for b in FRESH_BLOCKS)
            and all(entry[f"outer_{b}"]["npass"] >= 3 for b in FRESH_BLOCKS)
        )
        report["combinations"][label] = entry
        c = entry["canonical_0_15"]["mean"]
        f8 = entry["fresh_8000_8015"]["mean"]
        f16 = entry["fresh_16000_16015"]["mean"]
        o8 = entry["outer_fresh_8000_8015"]["mean"]
        o16 = entry["outer_fresh_16000_16015"]["mean"]
        print(
            f"{label:24s} canon={c:.9f} fresh8k={f8:.9f} fresh16k={f16:.9f} "
            f"outer8k={o8:.9f}({entry['outer_fresh_8000_8015']['npass']}/4) "
            f"outer16k={o16:.9f}({entry['outer_fresh_16000_16015']['npass']}/4) "
            f"holds={entry['holds_fresh_and_outer']}",
            flush=True,
        )

    winners = [k for k, v in report["combinations"].items() if v["holds_fresh_and_outer"]]
    headline = report["combinations"]["alpha0.50_full_q8n"]
    report["verdict"] = {
        "winners": winners,
        "any_combo_holds": bool(winners),
        "headline_fresh_8000": headline["fresh_8000_8015"]["mean"],
        "headline_fresh_16000": headline["fresh_16000_16015"]["mean"],
        "headline_delta_vs_section50_8000": headline["delta_fresh_8000_8015_vs_reference"],
        "headline_delta_vs_section50_16000": headline["delta_fresh_16000_16015_vs_reference"],
        "statement": (
            "0.7794527606760296 holds on canonical seeds only and is a seed artifact"
            if not winners
            else "at least one pre-declared combo survives fresh seeds and outer folds"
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
