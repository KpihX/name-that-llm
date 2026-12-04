#!/usr/bin/env python3
"""Corrected-F1 diagnostic for a label-free rule applied to an assembled stack (§82).

CRITICAL REINTERPRETATION (pre-declared BEFORE any scoring): F1's clean reference
0.4838 is the outer0 accuracy of a SINGLE plain lora24 head. On an ASSEMBLED stack
(§78: base12 outer0 0.742115 fixed / 0.751391 cross-fitted) the absolute F1<0.75
threshold is not comparable to a new candidate signal. For a post-processing rule
on an existing stack the contamination statistic is the OUTER0 DELTA against that
same base stack.

FROZEN PROTOCOL (no tuning, no selection, no label use in the rule):
  * target stack = FULL glm_combo (base12 + pb115, lo, lg, e2, p2x_g1, q8n_plain,
    glm), cross-fitted canonical_gate.gate_nm weights (TS pinned 0.45), exactly
    the §76/§77 assembly; T = 2.0 frozen from §76's unbiased selection.
  * control stack = base12, same cross-fitted assembly, same frozen T=2.
  * triple per stack: (a) outer0 argmax WITHOUT collision, (b) outer0 argmax WITH
    collision T=2, (c) delta = (b) - (a), using the verbatim label-free tmp/334
    jtheyogi decoder (mutual top-8 TF-IDF neighbors, cut=0.16, weight=0.5).
  * ACCEPT iff outer0_delta <= +0.01 AND §76's held-out stability is reproduced
    from collision_unbiased_meta.json (3/3 in-fold held blocks, ORACLE outer
    4/4 on all three blocks, INFERRED >=3/4 on all three blocks).
    If outer0_delta > +0.01 the rule memorizes outer0 -> REJECT.
  * Both interpretations are recorded (absolute F1 and corrected delta); no
    promotion, no tier/ledger/nbs change, no push/submit, no question tool.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/347_corrected_f1_assembled.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
META = OUT / "corrected_f1_assembled_meta.json"
T = 2.0  # frozen from §76; no sweep, no selection on any block here
DELTA_MAX = 0.01  # pre-declared acceptance ceiling on outer0 delta
REF = 0.7436545527933395


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m257 = _load("inferred_347", "tmp/257_pb115_inferred_groups.py")
m321 = _load("k3_347", "tmp/321_k3_decoder_sweep.py")
m334 = _load("wave_347", "tmp/334_new_kernel_wave_rules.py")


def outer0_acc(preds: np.ndarray, ctx: dict[str, Any]) -> float:
    """Verbatim tmp/342::outer0_acc."""
    return float((preds[ctx["m0"]] == ctx["y"][ctx["m0"]]).mean())


def triple(logits: np.ndarray, ctx: dict[str, Any], links: dict, ids: list[str]) -> dict[str, Any]:
    """(a) outer0 argmax, (b) outer0 with collision at frozen T, (c) delta."""
    plain = logits.argmax(1)
    _, ruled = m334.preds_with_rule(T * logits, np.arange(ctx["N"]), ctx, links, ids, "collision")
    a = outer0_acc(plain, ctx)
    b = outer0_acc(ruled, ctx)
    return {
        "outer0_argmax": a,
        "outer0_collision_T2": b,
        "outer0_delta": b - a,
        "n_flips_full": int((plain != ruled).sum()),
        "n_flips_outer0": int((plain[ctx["m0"]] != ruled[ctx["m0"]]).sum()),
    }


def check_stability() -> dict[str, Any]:
    """Reproduce §76's held-out stability verdict from its atomic meta (no rescoring)."""
    meta = json.loads((OUT / "collision_unbiased_meta.json").read_text(encoding="utf-8"))
    chosen = meta["chosen"]
    v = meta["verdict"]
    ok = (
        chosen["combo"] == "glm_combo"
        and chosen["T"] == T
        and v["n_infold_held_ge_bar"] == 3
        and all(v["in_fold_held_blocks_ge_bar"].values())
        and all(n == 4 for n in v["outer_folds_ge_bar"]["oracle"].values())
        and all(n >= 3 for n in v["outer_folds_ge_bar"]["inferred"].values())
        and v["survives_unbiased_T"]
    )
    return {
        "source": "assets/outputs/collision_unbiased_meta.json",
        "chosen_combo": chosen["combo"],
        "chosen_T": chosen["T"],
        "n_infold_held_ge_bar": v["n_infold_held_ge_bar"],
        "outer_oracle_ge_bar_counts": v["outer_folds_ge_bar"]["oracle"],
        "outer_inferred_ge_bar_counts": v["outer_folds_ge_bar"]["inferred"],
        "survives_unbiased_T": v["survives_unbiased_T"],
        "all_conditions_pass": bool(ok),
    }


def atomic(obj: dict[str, Any]) -> None:
    t = META.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(META)


def main() -> int:
    t0 = time.time()

    # Pre-declaration persisted BEFORE any outer0 collision number is computed.
    predeclared_at = datetime.now(timezone.utc).isoformat()
    atomic({
        "purpose": "corrected F1 guard for a label-free post-processing rule on an assembled stack (§82)",
        "status": "PREDECLARED_BEFORE_SCORING",
        "predeclared_at_utc": predeclared_at,
        "pre_declared_protocol": {
            "target": "FULL glm_combo (base12 + pb115, lo, lg, e2, p2x_g1, q8n_plain, glm), cross-fitted gate_nm, TS=0.45",
            "control": "base12, cross-fitted gate_nm, TS=0.45",
            "T": T,
            "T_source": "frozen from §76 unbiased selection (24000/32000 only); no sweep here",
            "statistic": "outer0_delta = outer0 argmax WITH collision minus WITHOUT, on the SAME assembled stack",
            "accept_rule": f"outer0_delta <= +{DELTA_MAX} AND §76 held-out stability reproduced",
            "reject_rule": f"outer0_delta > +{DELTA_MAX} => rule memorizes outer0 => reject",
            "tuning": "NONE - no T/weight/seed/combo selection, no label use in rule, no outer0 tuning",
        },
    })

    ctx = cg.context()
    base = cg.baseline(ctx)
    ref = float(base["baseline_nm"])
    assert abs(ref - REF) < 1e-6, f"REF drift: {ref} != {REF}"

    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links = m334.blind_neighbors(texts, ids, k=8)

    # §78 reproductions on base12: fixed BASE_REFERENCE_WEIGHTS and cross-fitted NM.
    z12 = cg.base_z(ctx)
    fixed12 = sum(w * z12[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    cf12 = m257.crossfit_weights(z12, ctx).sum(0)
    fixed12_outer0 = outer0_acc(fixed12.argmax(1), ctx)
    cf12_outer0 = outer0_acc(cf12.argmax(1), ctx)
    assert abs(fixed12_outer0 - 0.742115) < 1e-5, f"§78 fixed base12 drift: {fixed12_outer0}"
    assert abs(cf12_outer0 - 0.751391) < 1e-5, f"§78 crossfit base12 drift: {cf12_outer0}"

    # Control triple: base12, same assembly, same frozen T.
    base12_triple = triple(cf12, ctx, links, ids)

    # Target triple: FULL glm_combo with lo/lg, exactly §76/§77's assembly.
    full = m257.crossfit_weights(m321.build_signal_sets()["glm_combo"], ctx).sum(0)
    full_outer0_plain = outer0_acc(full.argmax(1), ctx)
    assert abs(full_outer0_plain - 0.7847866419294991) < 1e-6, (
        f"§77 glm_combo with lo/lg drift: {full_outer0_plain}"
    )
    glm_triple = triple(full, ctx, links, ids)

    stability = check_stability()
    accepts = bool(glm_triple["outer0_delta"] <= DELTA_MAX and stability["all_conditions_pass"])

    meta = {
        "purpose": "corrected F1 guard for a label-free post-processing rule on an assembled stack (§82)",
        "status": "COMPLETED",
        "predeclared_at_utc": predeclared_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "pre_declared_protocol": {
            "target": "FULL glm_combo (base12 + pb115, lo, lg, e2, p2x_g1, q8n_plain, glm), cross-fitted gate_nm, TS=0.45",
            "control": "base12, cross-fitted gate_nm, TS=0.45",
            "T": T,
            "T_source": "frozen from §76 unbiased selection (24000/32000 only); no sweep here",
            "statistic": "outer0_delta = outer0 argmax WITH collision minus WITHOUT, on the SAME assembled stack",
            "accept_rule": f"outer0_delta <= +{DELTA_MAX} AND §76 held-out stability reproduced",
            "reject_rule": f"outer0_delta > +{DELTA_MAX} => rule memorizes outer0 => reject",
            "tuning": "NONE - no T/weight/seed/combo selection, no label use in rule, no outer0 tuning",
        },
        "reference": {
            "REF": REF,
            "ref_reproduced": ref,
            "abs_diff": abs(ref - REF),
            "clean_single_head_ref": cg.CLEAN_REF_OUTER0,
        },
        "base12_outer0_reproductions": {
            "fixed_BASE_REFERENCE_WEIGHTS": fixed12_outer0,
            "fixed_expected": 0.742115,
            "crossfit_gate_nm": cf12_outer0,
            "crossfit_expected": 0.751391,
        },
        "triple_target_glm_combo_with_lo_lg": glm_triple,
        "triple_control_base12": base12_triple,
        "held_out_stability_76": stability,
        "corrected_guard": {
            "outer0_delta": glm_triple["outer0_delta"],
            "delta_ceiling": DELTA_MAX,
            "delta_pass": bool(glm_triple["outer0_delta"] <= DELTA_MAX),
            "stability_pass": stability["all_conditions_pass"],
            "accept": accepts,
        },
        "absolute_f1_interpretation": {
            "note": "§§77/80/81 applied absolute F1<0.75 vs the 0.4838 single-head reference to assembled stacks; those stacks already sit near/above 0.75 BEFORE the rule.",
            "glm_combo_assembled_outer0": full_outer0_plain,
            "base12_assembled_outer0": cf12_outer0,
            "absolute_F1_fails_before_rule": bool(full_outer0_plain >= 0.75),
        },
        "verdict": {
            "collision_decoder_legitimate_under_corrected_guard": accepts,
            "statement": (
                f"FULL glm_combo outer0 argmax {full_outer0_plain:.6f} -> collision T=2 "
                f"{glm_triple['outer0_collision_T2']:.6f}, delta {glm_triple['outer0_delta']:+.6f} "
                f"(ceiling +{DELTA_MAX:.2f}); base12 control delta {base12_triple['outer0_delta']:+.6f}; "
                f"§76 held-out stability pass={stability['all_conditions_pass']}. "
                f"{'Corrected guard PASSES: §77 rejection was a guard misapplication.' if accepts else 'Corrected guard FAILS: rule memorizes outer0 -> §77 rejection stands.'}"
            ),
            "caveats": [
                "Both interpretations are recorded; absolute F1 remains a separate structural provenance concern for the OOF-readout family (§§34/75/78/80).",
                "Local k=2 proxy only; no fresh live LB re-read; rule absent from every submitted kernel.",
                "No promotion, no tier/ledger/nbs change, no push/submit, no question tool.",
            ],
        },
        "leakage_controls": [
            "T=2 inherited frozen from §76; no sweep or selection on any block in this test",
            "collision decoder is the verbatim label-free tmp/334 rule (text-only mutual TF-IDF neighbors)",
            "ensemble weights are the exact cross-fitted canonical_gate fit (TS pinned 0.45)",
            "no test data, no outer0 tuning, no GPU/xssh, no heavy download",
        ],
        "compute": "light local CPU only (OMP_NUM_THREADS=1); no xssh/GPU/download; no push/submit; no ledger/nbs change",
        "elapsed_s": time.time() - t0,
    }
    atomic(meta)
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
