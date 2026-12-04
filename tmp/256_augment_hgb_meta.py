#!/usr/bin/env python3
"""Append the contamination-guard diagnostic and final verdict to the atomic meta.

Read-only w.r.t. experiments; rewrites only assets/outputs/hgb_stack_fixed_meta.json
atomically (preserving every existing field). Run after tmp/254 and tmp/255.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "assets" / "outputs" / "hgb_stack_fixed_meta.json"

d = json.loads(META.read_text(encoding="utf-8"))
d["contamination_guard_diagnostic"] = {
    "script": "tmp/255_hgb_guard_diagnostic.py",
    "hgb_oof_argmax_full_train": 0.785429,
    "hgb_oof_argmax_outer0": 0.823748,
    "linear_full_glm_argmax_outer0": 0.784787,
    "clean_outer0_ref_exp62": 0.4838,
    "gap_hgb_vs_clean_ref": 0.823748 - 0.4838,
    "F1_outer0": 0.823748,
    "F1_pass": False,
    "F2_corr": 0.810731,
    "F3_gain": 0.019130,
    "all_guards_pass": False,
    "interpretation": (
        "HGB outer0 argmax 0.823748 vs clean ref 0.4838 (gap +0.34) is the exact "
        "contamination signature that rejected ll8v5 (0.82) and shadowes (0.93); "
        "F1 >= 0.75 => mandatory reject. The accepted linear full+glm stack also "
        "shows outer0 0.784787, i.e. the whole 18-signal feature family rests on "
        "OOF readouts with unverified provenance (lo/lg beyond fold0, svc_prefit). "
        "The nonlinear gain is therefore not established as leak-free."
    ),
}
d["verdict"]["numerical_beats_linear"] = True
d["verdict"]["mandatory_F1_guard_pass"] = False
d["verdict"]["final"] = (
    "NUMERICALLY beats linear full+glm on FRESH 128-draw (0.787980/0.785403 vs "
    "0.760933/0.759521) AND prompt-disjoint outer1-4 (oracle 0.780111 / inferred "
    "0.782075 vs 0.757839/0.755532), 4/4 oracle folds >= 0.765. BUT fails the "
    "mandatory F1 contamination guard (outer0 0.823748 vs 0.4838 clean ref, +0.34) "
    "=> REJECT / close family; no promotion, no tier/ledger/nbs change, no submit."
)
d["verdict"]["family_closed"] = True

tmp = META.with_suffix(".json.tmp")
tmp.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
tmp.replace(META)
print(f"augmented {META}")
