#!/usr/bin/env python3
"""Atomically enrich assets/outputs/new_kernel_wave_meta.json with the wave audit."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
P = OUT / "new_kernel_wave_meta.json"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def main() -> None:
    m = json.loads(P.read_text())
    temp = load("new_kernel_wave_collision_temp_meta.json")
    dec = load("new_kernel_wave_collision_decisive_meta.json")
    inf = load("new_kernel_wave_collision_inferred_meta.json")
    d128 = load("new_kernel_wave_collision_128draws_meta.json")

    m["kernel_inventory"] = [
        {"slug": "kozykappa/0-730-glm-queue-ramp-curly-free-glm-queue", "short": "kozykappa_glm_ramp",
         "ipynb_bytes": 308430, "n_cells": 34,
         "mechanism": "GLM queue ramp 0.50->0.60 over positions 30-40% + curly-quote demotion; "
                      "otherwise identical to the 0.730 APEX fork",
         "portable_oof": False, "new_rule": "glm_queue_ramp (tested)"},
        {"slug": "jtheyogi/exp29-fast-comp-stack", "short": "jtheyogi_exp29",
         "ipynb_bytes": 332171, "n_cells": 38,
         "mechanism": "fast comp-stack experts (stylegram/ultrabert/tokattn_deb) + 379-d stylometry "
                      "+ curly-free tanh-4 GLM queue + k=8/cut=0.16 family collision",
         "portable_oof": False, "new_rule": "family_collision (tested)"},
        {"slug": "jtheyogi/exp28-stylometry-boundary-collision", "short": "jtheyogi_exp28",
         "ipynb_bytes": 332458, "n_cells": 38,
         "mechanism": "same Stage-3 family collision as exp29; 379-d stylometry LGBM (w=0.06)",
         "portable_oof": False, "new_rule": "family_collision (identical to exp29)"},
        {"slug": "flexonafft/ntl-when-the-ensemble-disagrees", "short": "flexonafft_disagrees",
         "ipynb_bytes": 300958, "n_cells": 40,
         "mechanism": "Experiment 61 paired Qwen reader: 5-class (gemini-3.7-flash, glm-5.3, "
                      "glm-5.3-flash, kimi-k3, qwen3.8-max) residual head fitted on 128 prompts of "
                      "markbarney/ntl-matched-passages-five-models-1k, validated on 32",
         "portable_oof": False, "new_rule": "fitted 5-class residual head - rejected: labels used in fit, "
                                           "5 classes only, requires Qwen3-8B features not shipped as OOF"},
        {"slug": "noahwinkelman/reading-unseen-authors-in-batches", "short": "noahwinkelman_batches",
         "ipynb_bytes": 5396, "n_cells": 3,
         "mechanism": "frozen 2-encoder (modernbert/desklib) readout author-transfer.npz from "
                      "nuridudak/ntl-two-stage-encoders; 0.60/0.40 + sign-sqrt cross features; "
                      "0.68*base+0.32*standardized(features@coef.T+intercept)",
         "portable_oof": False,
         "new_rule": "frozen calibration readout - rejected: coef fitted on labels, needs 2 encoder "
                     "backbones not available as OOF; author-transfer.npz is NOT in the dataset's "
                     "14-file listing"},
        {"slug": "rzoforai/name-that-llm-validate-on-unseen-prompts", "short": "rzoforai_unseen",
         "ipynb_bytes": 8013, "n_cells": 7,
         "mechanism": "StratifiedGroupKFold vs StratifiedKFold audit with char 3-5 TF-IDF + LinearSVC "
                      "(0.306 vs 0.160 BA); no attachments at all",
         "portable_oof": False, "new_rule": "none - validation protocol only, already covered by §§37-68"},
    ]
    m["dataset_inventory"] = {
        "checked": [
            "seyitkaangunes/ntl-extra-api-passages (text CSVs, 3 files)",
            "dophuchung/ntl-proxy-generations (text CSV, 1 file)",
            "lucasboesen/ntl-free-proxy-generations (text CSV, 1 file)",
            "pjmathematician/ultrabert-380m-ntl (5 x 755 MB fold model.safetensors, weight-only)",
            "nuridudak/ntl-two-stage-encoders (14 files: 2 safetensors ~800 MB each, "
            "light_members.npz 136 MB, fusion.json, tokenizers - no OOF; author-transfer.npz absent)",
        ],
        "verdict": "No new fold-held (2699,18) OOF matrix or portable readout attachment in any "
                   "dataset referenced by the six kernels; all are text pools, weights, or already-mined.",
        "note": "No small files were downloaded: every candidate was excluded by content, not force-fitted.",
    }
    m["no_new_fold_held_oof"] = True
    m["followups"] = {
        "temp_sweep": "assets/outputs/new_kernel_wave_collision_temp_meta.json (tmp/335)",
        "decisive_stability": "assets/outputs/new_kernel_wave_collision_decisive_meta.json (tmp/336)",
        "inferred_groups": "assets/outputs/new_kernel_wave_collision_inferred_meta.json (tmp/337)",
        "draw128": "assets/outputs/new_kernel_wave_collision_128draws_meta.json (tmp/339)",
    }
    gl2 = dec["cells"]["glm_combo"]["T2"]
    gl1 = dec["cells"]["glm_combo"]["T1"]
    inf_summary = {
        "in_fold": {b: {"argmax": v["argmax"], "collision": v["collision"]}
                    for b, v in inf["in_fold"].items()},
        "outer": {name: {b: {"argmax": v["argmax"], "collision": v["collision"]}
                         for b, v in e.items()} for name, e in inf["outer"].items()},
        "outer_folds_ge_bar": {
            b: int(sum(v[b]["collision"] >= 0.765 for v in inf["outer"].values()))
            for b in ("fresh8000", "fresh16000")
        },
    }
    m["final_verdict"] = {
        "collision_rule_at_T1": {
            "flips_in_fold": {lab: v["T1"]["n_flipped_infold"]
                              for lab, v in temp["cells"].items()},
            "gains_in_fold": {lab: {
                b: temp["cells"][lab]["T1"][b]["collision"] - temp["cells"][lab]["T1"][b]["argmax"]
                for b in ("canonical", "fresh8000", "fresh16000")} for lab in temp["cells"]},
            "note": "real but tiny (+0.0009..+0.0030); no block reaches 0.765 for weak combos",
        },
        "collision_rule_at_T2_glm_combo": {
            "in_fold_blocks": gl2["infold_collision"],
            "n_infold_blocks_ge_0765": gl2["n_infold_blocks_pass"],
            "outer_mean": gl2["outer_mean"],
            "outer_nfolds_ge_0765": gl2["outer_nfolds_pass"],
            "passes_stability_rule": gl2["passes_stability_rule"],
            "control_T1": {"in_fold_blocks": gl1["infold_collision"],
                           "outer_mean": gl1["outer_mean"],
                           "outer_nfolds_ge_0765": gl1["outer_nfolds_pass"]},
        },
        "deployment_matched_inferred_groups": inf_summary,
        "draw128_confirmation": {
            "in_fold": {b: {"argmax": v["argmax"], "collision": v["collision"]}
                        for b, v in d128["in_fold"].items()},
            "outer": {name: {b: {"argmax": v["argmax"], "collision": v["collision"]}
                             for b, v in e.items()} for name, e in d128["outer"].items()},
            "n_infold_blocks_ge_bar": d128["n_infold_blocks_ge_bar"],
            "outer_nfolds_ge_bar": d128["outer_nfolds_ge_bar"],
            "note": "128 k=2 draws per fold/block; gains +0.027..+0.032 in-fold survive; "
                    "outer1-4 all >=0.765 on both FRESH blocks",
        },
        "ramp_signal": {
            "guard_all_pass": m["ramp"]["guard"]["all_guards_pass"],
            "gate": m["ramp"]["guard"]["gate"],
            "combo_comparison": m["ramp"]["combos"],
            "verdict": "guard-passing but not a stable combo gain (canonical/fresh8000 slightly worse, "
                       "fresh16000/outer marginally better); not promoted",
        },
        "caveats": [
            "T=2 is a fixed scalar from a PRE-DECLARED grid {1,2,4,8}; the winning T was read off "
            "the evaluation blocks, so it carries selection bias. T=4 also gives 5/5 in-fold blocks "
            "and 3/4 outer folds on one block, so the effect is not a one-point spike.",
            "T scales z-scored ensemble logits to mimic the calibrated-posterior input the notebook "
            "feeds the rule; no label-dependent calibration was fitted.",
            "Oracle groups in tmp/336; tmp/337 repeats the winner with text-inferred k=150 groups "
            "(no prompt_id) and it still holds 4/4 outer folds on both FRESH blocks.",
            "No fresh live Kaggle leaderboard re-read this cycle (last recorded Top-3 ~0.809-0.820 "
            "is history, not a new claim); best verified local k=2 numbers ~0.79-0.80 remain below it.",
            "No push, no submit, no ledger/nbs change, no question tool.",
        ],
    }
    m["compute"] = "light local CPU only (OMP_NUM_THREADS=1); no xssh/GPU/download/test data"
    t = P.with_suffix(".json.tmp")
    t.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    t.replace(P)
    print(f"finalized {P}: {len(P.read_text())} bytes, {len(m['kernel_inventory'])} kernels")


if __name__ == "__main__":
    main()
