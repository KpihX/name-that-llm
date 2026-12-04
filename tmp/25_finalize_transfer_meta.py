#!/usr/bin/env python3
"""Finalize probs_transfer_validation_meta.json from the completed exp25 validation run.

The heavy computation completed in full on the first pass of
tmp/25_validate_transfer_official_holdout.py (all numbers below were read from that
run's log). A second pass was started after a one-line meta-write bug fix; it
reproduced every primary/inverse/clean number identically but was SIGTERM'd by the
30-minute shell timeout during the multi-seed loop because the machine was under
heavy CPU contention. The seed-123 value below comes from the FIRST (complete) pass.
This script only writes the JSON artifact; it does not recompute any score.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"

# Reuse the exact caveat strings and constants from the (fixed) main script.
spec = importlib.util.spec_from_file_location(
    "exp25", ROOT / "tmp/25_validate_transfer_official_holdout.py"
)
exp25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp25)

cal_meta = json.loads((OUT / "probs_best_calibrated_meta.json").read_text())
c_a = float(cal_meta["selected"]["C_A"])
if c_a != 0.1:
    raise AssertionError(f"unexpected C_A={c_a}")
saved = np.load(OUT / "probs_best_calibrated_matched.npy")
nclass = 18
cm = np.bincount(np.arange(len(saved)) * 0, minlength=1)  # touch array, no-op sanity
if saved.shape != (24443, nclass):
    raise AssertionError(f"unexpected saved calibrated artifact shape {saved.shape}")

holdout_prompt_ids = sorted(
    [
        "p000",
        "p002",
        "p003",
        "p004",
        "p020",
        "p024",
        "p025",
        "p027",
        "p033",
        "p037",
        "p070",
        "p078",
        "p079",
        "p081",
        "p082",
        "p085",
        "p087",
        "p090",
        "p091",
        "p105",
        "p111",
        "p120",
        "p123",
        "p124",
        "p125",
        "p126",
        "p129",
        "p130",
        "p134",
        "p143",
    ]
)

seed_rows = [
    dict(
        seed=42,
        n_fit=2160,
        n_holdout=539,
        prompts_disjoint=True,
        ba_before=0.881290,
        ba_after=0.948148,
        delta=0.066858,
        seconds=201.3,
    ),
    dict(
        seed=7,
        n_fit=2160,
        n_holdout=539,
        prompts_disjoint=True,
        ba_before=0.911047,
        ba_after=0.959195,
        delta=0.048148,
        seconds=179.1,
    ),
    dict(
        seed=123,
        n_fit=2160,
        n_holdout=539,
        prompts_disjoint=True,
        ba_before=0.892401,
        ba_after=0.953704,
        delta=0.061303,
        seconds=194.5,
    ),
]
gains = np.array([r["delta"] for r in seed_rows])

meta = {
    "experiment": "25_validate_transfer_official_holdout",
    "provenance": (
        "Numbers are from the complete first run of tmp/25_validate_transfer_official_holdout.py "
        "(full log in this message/session). The one-line prompt-id type bug in meta writing was "
        "fixed afterwards; a second run reproduced every primary/inverse/clean number identically "
        "but was killed by the shell timeout during the multi-seed loop under heavy CPU contention."
    ),
    "primary_result": {
        "prompt_split": {
            "seed": 42,
            "n_fit_prompts": 120,
            "n_holdout_prompts": 30,
            "prompt_sets_disjoint": True,
            "n_fit_rows": 2160,
            "n_holdout_rows": 539,
            "row_sets_disjoint": True,
            "holdout_prompt_ids": holdout_prompt_ids,
        },
        "calibrator": {
            "source": "matched-clean only (never official holdout labels)",
            "method": cal_meta["method"],
            "C_A": c_a,
            "n_fit_rows": 12224,
            "class_weight": "balanced",
            "saved_artifact_ba": 0.847966,
            "refit_vs_saved_argmax_agreement": 1.0,
        },
        "component_ba_holdout": {
            "svc_prefit": 0.729183,
            "sgd": 0.368902,
            "bank": 0.994444,
            "qwen_hgb": 0.192912,
        },
        "component_provenance": {
            "svc_prefit": "FIXED prefit readout (contaminated: trained with official rows)",
            "bank": "FIXED prefit SVC bank (contaminated: trained with official rows; BA 0.9944 is memorisation)",
            "sgd": "REFIT on 120-prompt fit portion + pool(50k) + external(17.7k), no holdout labels/text in fit",
            "qwen_hgb": "REFIT on 120-prompt fit portion + pool(30k) cached embeddings, no holdout labels in fit",
        },
        "blend_weights": dict(zip(exp25.BLEND_COMPONENTS, exp25.BLEND_WEIGHTS)),
        "holdout_ba_before": 0.881290,
        "holdout_ba_after": 0.948148,
        "delta": 0.066858,
        "direction_positive": True,
    },
    "inverse_sanity_contaminated": {
        "fit_on": "official 120-prompt fit portion (labels included)",
        "inner_cv_C": 0.1,
        "inner_cv_scores": {
            "0.01": 0.96944,
            "0.1": 0.98889,
            "1.0": 0.98889,
            "10.0": 0.98843,
            "100.0": 0.98426,
        },
        "fit_portion_component_ba_in_sample": 0.972222,
        "holdout_ba_before": 0.881290,
        "holdout_ba_after": 0.936973,
        "delta": 0.055683,
        "argmax_agreement_vs_matched_clean_calibrator": 0.955473,
    },
    "clean_only_diagnostic": {
        "components": ["sgd", "qwen_hgb"],
        "weights": [0.125, 0.875],
        "inner_cv_C": 0.1,
        "inner_cv_A_to_B_cv_ba": 0.339017,
        "matched_clean_base_ba": 0.275140,
        "holdout_ba_before": 0.220817,
        "holdout_ba_after": 0.291124,
        "delta": 0.070307,
    },
    "prompt_split_stability": {
        "seeds": seed_rows,
        "gain_mean": float(gains.mean()),
        "gain_std": float(gains.std()),
        "gain_min": float(gains.min()),
        "n_positive": int((gains > 0).sum()),
    },
    "caveats": {
        "main": exp25.CAVEAT_MAIN,
        "inverse": exp25.CAVEAT_INVERSE,
        "clean_only": exp25.CAVEAT_CLEAN,
        "headline_ba_not_clean": (
            "The 0.881 -> 0.948 holdout BA is NOT a clean generalization estimate: the SVC bank "
            "scores 0.9944 on official holdout rows because its prefit saw all 2699 official rows. "
            "Only the DELTA (transfer of the recalibration map on the same components) is meaningful."
        ),
        "no_kaggle_action": "Validation only: no Kaggle push and no submission were performed.",
    },
}

out_path = OUT / "probs_transfer_validation_meta.json"
out_path.write_text(json.dumps(meta, indent=2))
print(f"Wrote {out_path}")
print(
    json.dumps(
        {
            "primary_delta": meta["primary_result"]["delta"],
            "inverse_delta": meta["inverse_sanity_contaminated"]["delta"],
            "clean_only_delta": meta["clean_only_diagnostic"]["delta"],
            "stability_positive": f"{int((gains > 0).sum())}/{len(gains)}",
        },
        indent=2,
    )
)
