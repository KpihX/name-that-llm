#!/usr/bin/env python3
"""Audit Dec-01/02 NTL artifacts: what is actually in the new small files/kernels.

Light inspection only: no model fitting, no OOF imputation, no submission.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "assets/inputs/new_oof6"
TRAIN = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv", dtype={"id": str})
report: dict = {"train_rows": len(TRAIN)}

fx = pd.read_parquet(NEW / "forensic_xray/train_forensic_features.parquet")
report["forensic"] = {
    "shape": list(fx.shape),
    "columns_head": list(fx.columns[:12]),
    "id_coverage": int(fx["id"].isin(set(TRAIN.id)).sum()) if "id" in fx else None,
    "prompt_coverage": int(fx["prompt_id"].nunique()) if "prompt_id" in fx else None,
    "label_column": "model" in fx,
    "prediction_columns": [c for c in fx.columns if c.startswith(("p_", "pred_", "logit", "prob"))],
}
sy = pd.read_csv(
    NEW / "stylometry/stylometry_features_train.csv", dtype={"id": str, "prompt_id": str}
)
report["stylometry"] = {
    "shape": list(sy.shape),
    "id_coverage": int(sy.id.isin(set(TRAIN.id)).sum()),
    "prompt_coverage": int(sy.prompt_id.nunique()),
    "label_column": "model" in sy.columns,
    "prediction_columns": [c for c in sy.columns if c.startswith(("p_", "pred_", "logit", "prob"))],
}
for name in (
    "groupkfold_cv_ablation.csv",
    "confusion_matrix_18x18_groupkfold.csv",
    "variance_decomposition_116.csv",
    "model_dna_profiles_18.csv",
    "sibling_battleground_discriminators.csv",
):
    d = pd.read_csv(NEW / "forensic_xray" / name)
    report.setdefault("forensic_tables", {})[name] = {
        "shape": list(d.shape),
        "columns": list(d.columns[:6]),
    }

kdir = ROOT / "tmp/new_kernel_audit"
refs: dict[str, list[str]] = {}
for nb in sorted(kdir.glob("**/*.ipynb")):
    txt = nb.read_text(encoding="utf-8", errors="replace")
    hits = set()
    for m in re.findall(r"kaggle\.com/(?:datasets|models|code)/[A-Za-z0-9_./-]+", txt):
        hits.add(m.rstrip("?)'\"\\,.;"))
    for m in re.findall(r"[\w./-]+\.(?:np[yz]|parquet|csv|safetensors|joblib)", txt):
        if any(k in m.lower() for k in ("oof", "logit", "readout", "prob")):
            hits.add(m)
    refs[str(nb.relative_to(ROOT))] = sorted(hits)
report["kernel_artifact_refs"] = refs

out = ROOT / "assets/outputs/new_dec_artifact_audit.json"
t = out.with_suffix(".json.tmp")
t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
t.replace(out)
print(json.dumps(report, indent=2))
