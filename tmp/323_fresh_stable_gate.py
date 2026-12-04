#!/usr/bin/env python3
"""Decisive multi-seed stability test of pre-declared guard-passing combinations.

Question: is ANY pre-declared combination of the guard-passing signals stable at
>=0.765 under the canonical k=2 gate, on multiple untouched seed blocks AND on
prompt-disjoint outer folds? Sections 47/52/56/57/60/62 established that every
previous canonical in-fold "best" this campaign was a seed artifact (fresh-seed
drops of 0.018-0.027). This script fixes the combinations BEFORE scoring, then
re-scores them with exact ``canonical_gate.gate_nm`` cross-fitted weights:

* in-fold: canonical seeds 0-15 plus four untouched FRESH 8000/16000/24000/
  32000-8015/16015/24015/32015 blocks (five 16-draw blocks total);
* prompt-disjoint outer1-4 on two untouched FRESH blocks (8000, 16000), with
  weights fitted strictly on the other four prompt folds.

Ten pre-declared combos: the exact §60 C4 control plus nine pool-restricted
variants. Pool (guard-passing, orthogonal): pb115, glm_marginal_0.60, hgb_l15,
hgb_l31, famspec, svc_cal, pb115_center_k150, q8n_plain, e2, p2x_g1. The C4
control alone inherits lo/lg from the published §60 C4 template. No weight,
seed or outer0 tuning; no test data, no GPU, no push/submit.

Reuse (no duplicate implementations):
* ``tmp/250_signal_combo.py:load_candidates``;
* ``tmp/308_pb115_alt_heads_combos.py:load_heads``;
* ``tmp/257_pb115_inferred_groups.py:crossfit_weights`` + ``score_canonical``
  (bit-identical to the fitting/scoring halves of ``canonical_gate.gate_nm``);
* ``tmp/246_candidate_multisplit.py:outer_rows`` + ``k2_score_on_rows``.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/323_fresh_stable_gate.py \
      --out assets/outputs/fresh_stable_gate_meta.json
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
GLM_ALPHA = "0.60"
SEED_BLOCKS: dict[str, list[int]] = {
    "canonical_0_15": list(range(16)),
    "fresh_8000_8015": list(range(8000, 8016)),
    "fresh_16000_16015": list(range(16000, 16016)),
    "fresh_24000_24015": list(range(24000, 24016)),
    "fresh_32000_32015": list(range(32000, 32016)),
}
FRESH_BLOCKS = tuple(k for k in SEED_BLOCKS if k.startswith("fresh_"))
OUTER_BLOCKS = {
    "fresh_8000_8015": 8000,
    "fresh_16000_16015": 16000,
}
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")

# Global signal order, fixed before any score. The first nine entries match
# §314's SIGNAL_ORDER so the C4_exact control reproduces §60 C4 bit-for-bit.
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
    "hgb_l31",
    "svc_cal",
    "pb115_center_k150",
)
C4_EXACT = ["pb115", "lo", "lg", "e2", "p2x_g1", "hgb_l15", "famspec", "glm"]
POOL_FULL = ["pb115", "e2", "p2x_g1", "hgb_l15", "famspec", "glm"]

# (label, candidate names, expected canonical value or None, provenance).
COMBOS: tuple[tuple[str, list[str], float | None, str], ...] = (
    ("C4_exact", C4_EXACT, None, "§60 C4 publication control (inherits lo/lg)"),
    ("C4_pool", POOL_FULL, None, "§60 C4 restricted to the guard-passing pool"),
    ("C4_pool_q8n", POOL_FULL + ["q8n_plain"], None, "C4_pool + q8n_plain"),
    ("C4_pool_svc", POOL_FULL + ["svc_cal"], None, "C4_pool + svc_cal"),
    ("C4_pool_l31", POOL_FULL + ["hgb_l31"], None, "C4_pool + hgb_l31"),
    (
        "C4_pool_center",
        POOL_FULL + ["pb115_center_k150"],
        None,
        "C4_pool + pb115_center_k150",
    ),
    (
        "C4_pool_svc_l31",
        POOL_FULL + ["svc_cal", "hgb_l31"],
        None,
        "C4_pool + svc_cal + hgb_l31",
    ),
    (
        "C4_pool_q8n_svc",
        POOL_FULL + ["q8n_plain", "svc_cal"],
        None,
        "C4_pool + q8n_plain + svc_cal",
    ),
    (
        "C4_pool_q8n_center",
        POOL_FULL + ["q8n_plain", "pb115_center_k150"],
        None,
        "C4_pool + q8n_plain + pb115_center_k150",
    ),
    (
        "C4_pool_all",
        POOL_FULL + ["hgb_l31", "svc_cal", "pb115_center_k150", "q8n_plain"],
        None,
        "C4_pool + all remaining guard-passing pool signals",
    ),
)


def _load(alias: str, filename: str) -> Any:
    """Load a numbered tmp/ experiment module under a stable alias."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {filename}")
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
    """Summarise per-fold scores with the >=PASS_BAR fold pass count."""
    return {
        "mean": res["mean"],
        "std": res["std"],
        "n_draws": res["n_draws"],
        "per_fold": res["per_fold"],
        "npass_folds": int(sum(v >= PASS_BAR for v in res["per_fold"].values())),
        "pass_mean": bool(res["mean"] >= PASS_BAR),
    }


def atomic_write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Score all ten pre-declared combos and write the atomic stability meta."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "fresh_stable_gate_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    sc = _load("signal_combo_323", "250_signal_combo.py")
    heads = _load("alt_heads_323", "308_pb115_alt_heads_combos.py")
    r257 = _load("inferred_257_for_323", "257_pb115_inferred_groups.py")
    r246 = _load("multisplit_246_for_323", "246_candidate_multisplit.py")

    ctx = cg.context()
    baseline = cg.baseline(ctx)
    ref = float(baseline["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref} != {REF}")
    print(f"REF reproduced: {ref:.16f}", flush=True)

    base, cands = cg.base_z(ctx), sc.load_candidates()
    cands.update(heads.load_heads())
    cands["glm"] = cg.normz(np.load(OUT / f"glm_marginal_{GLM_ALPHA}_oof.npy"))
    cands["pb115_center_k150"] = cg.normz(np.load(OUT / "pb115_centered_k150_oof_logits.npy"))
    for name, arr in cands.items():
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"bad candidate {name}: shape {arr.shape}")

    c4_ref = json.loads((OUT / "glm_alt_stack_meta.json").read_text())["combinations"][
        "C4_full_glm"
    ]["canonical_0_15"]["mean"]

    report: dict[str, Any] = {
        "protocol": "predeclared_combos_exact_gate_nm_k2_infold_5_blocks_outer_2_fresh_blocks",
        "note": (
            "No weight/seed/outer0 tuning. Exact canonical_gate cross-fitted TS-pinned "
            "Nelder-Mead weights (tmp/257.crossfit_weights == tmp/246.fit_weights); "
            "oracle prompt groups, plain argmax, 16 k=2 draws per fold. Outer1-4 weights "
            "fit outside the evaluated fold. Light local CPU only (OMP_NUM_THREADS=1), "
            "no xssh/GPU/test data, no push/submit."
        ),
        "baseline_ref": REF,
        "baseline_reproduced": ref,
        "pass_bar": PASS_BAR,
        "glm_alpha": GLM_ALPHA,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in SEED_BLOCKS.items()},
        "fresh_blocks": list(FRESH_BLOCKS),
        "outer_blocks": {k: [v, v + 15] for k, v in OUTER_BLOCKS.items()},
        "outer_folds": list(OUTER_FOLDS),
        "signal_order": list(SIGNAL_ORDER),
        "combinations": {},
        "reproduction": {},
    }

    for label, names, expected, provenance in COMBOS:
        z = build_z(base, cands, names)
        entry: dict[str, Any] = {
            "signals": names,
            "provenance": provenance,
            "expected_canonical_reference": expected,
        }

        # (a) Exact gate_nm weights, scored on all five seed blocks.
        W = r257.crossfit_weights(z, ctx, fit_rows=None)
        for block, seeds in SEED_BLOCKS.items():
            entry[block] = block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))
        if label == "C4_exact":
            gate, _ = cg.gate_nm(z, ctx)
            entry["gate_nm_abs_diff"] = abs(gate - entry["canonical_0_15"]["mean"])
            if abs(gate - entry["canonical_0_15"]["mean"]) >= 1e-9:
                raise RuntimeError(f"gate_nm mismatch for {label}: {gate} vs {entry}")
            if abs(gate - c4_ref) >= 1e-9:
                raise RuntimeError(f"§60 C4 canonical mismatch: {gate} vs {c4_ref}")
            report["reproduction"] = {
                "C4_exact_canonical": gate,
                "sec60_c4_canonical": c4_ref,
                "abs_diff": abs(gate - c4_ref),
                "gate_nm_abs_diff": entry["gate_nm_abs_diff"],
            }

        # (b) Prompt-disjoint outer1-4 on two untouched FRESH seed blocks.
        outer: dict[str, Any] = {}
        for fold in OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            W_out = r257.crossfit_weights(z, ctx, fit_rows)
            outer[fold] = {
                "n_rows": int(len(rows)),
                **{
                    block: r246.k2_score_on_rows(W_out, ctx, rows, seed_offset=offset, n_draws=16)
                    for block, offset in OUTER_BLOCKS.items()
                },
            }
            for block in OUTER_BLOCKS:
                outer[fold][f"npass_{block}"] = bool(outer[fold][block] >= PASS_BAR)
        entry["outer_folds"] = outer
        for block in OUTER_BLOCKS:
            vals = [outer[f][block] for f in OUTER_FOLDS]
            entry[f"outer_{block}"] = {
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "npass_4": int(sum(v >= PASS_BAR for v in vals)),
                "per_fold": {f: outer[f][block] for f in OUTER_FOLDS},
            }

        n_ge_5 = int(sum(entry[b]["mean"] >= PASS_BAR for b in SEED_BLOCKS))
        n_ge_fresh4 = int(sum(entry[b]["mean"] >= PASS_BAR for b in FRESH_BLOCKS))
        ge3_outer = int(sum(entry[f"outer_{b}"]["npass_4"] >= 3 for b in OUTER_BLOCKS))
        entry.update(
            {
                "in_fold_n_ge_0765_of_5": n_ge_5,
                "in_fold_n_ge_0765_of_4_fresh": n_ge_fresh4,
                "outer_fresh_blocks_with_ge3_of_4": ge3_outer,
                "holds_4of5_and_ge3outer_2fresh": bool(n_ge_5 >= 4 and ge3_outer >= 2),
                "holds_all4fresh_and_ge3outer_2fresh": bool(n_ge_fresh4 == 4 and ge3_outer >= 2),
            }
        )
        report["combinations"][label] = entry
        infold = " ".join(f"{b.split('_')[1]}={entry[b]['mean']:.6f}" for b in SEED_BLOCKS)
        o8 = entry[f"outer_{FRESH_BLOCKS[0]}"]
        o16 = entry[f"outer_{FRESH_BLOCKS[1]}"]
        print(
            f"{label:18s} in-fold: {infold} | outer8k={o8['mean']:.6f}({o8['npass_4']}/4) "
            f"outer16k={o16['mean']:.6f}({o16['npass_4']}/4) "
            f"holds={entry['holds_4of5_and_ge3outer_2fresh']}",
            flush=True,
        )
        atomic_write(args.out, report)

    winners = [k for k, v in report["combinations"].items() if v["holds_4of5_and_ge3outer_2fresh"]]
    strict_winners = [
        k for k, v in report["combinations"].items() if v["holds_all4fresh_and_ge3outer_2fresh"]
    ]
    report["verdict"] = {
        "winners_ge4of5_infold_and_ge3outer_2fresh": winners,
        "strict_winners_all4fresh_infold_and_ge3outer_2fresh": strict_winners,
        "any_combo_holds": bool(winners),
        "primary_rule": "in-fold mean >= 0.765 on >=4 of 5 seed blocks AND >=3/4 "
        "prompt-disjoint outer folds >= 0.765 on >=2 FRESH blocks",
        "strict_rule": "in-fold mean >= 0.765 on all 4 FRESH blocks AND >=3/4 outer "
        "folds on >=2 FRESH blocks",
        "statement": (
            "at least one pre-declared combo is stable at >=0.765 across fresh seeds "
            "and prompt-disjoint outer folds"
            if winners
            else "no pre-declared guard-passing combination is stable at >=0.765 "
            "across fresh seed blocks and prompt-disjoint outer folds"
        ),
    }
    report["elapsed_s"] = float(time.time() - t0)
    atomic_write(args.out, report)
    print(f"verdict: {report['verdict']['statement']}", flush=True)
    print(f"saved {args.out} in {report['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
