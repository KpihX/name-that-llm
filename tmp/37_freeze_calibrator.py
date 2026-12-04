#!/usr/bin/env python3
"""37_freeze_calibrator.py - Export the exact deployed calibrator coef/intercept (audit defect #3).

The deployed pipeline (exp22/24) picked C by inner CV under sklearn 1.8.0 -> C=0.1.
Re-running CV under sklearn 1.9.1 picks C=1.0 and shifts BA. Freezing coef/intercept makes
the notebook's calibrator deterministic across sklearn versions: no inner CV at inference.
"""

import warnings

warnings.filterwarnings("ignore")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
SEED = 42
EPS = 1e-12
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

# --- load exact artifacts from the frozen deployed run ---
meta = json.load(open(OUT / "probs_best_calibrated_meta.json"))
C_A = meta["selected"]["C_A"]  # 0.1 from sklearn 1.8.0 inner CV
base = np.load(OUT / "probs_best_blend_matched.npy").astype(np.float64)
matched = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
le = LabelEncoder().fit(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"])
y = le.transform(matched["model"].tolist())
assert base.shape == (len(matched), 18)
L = np.log(np.clip(base, EPS, 1.0))

# A half (seed 42, balanced) = the fitting half used by the deployed calibrator
rng = np.random.default_rng(SEED)
A = []
for c in np.unique(y):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    A.extend(idx[: int(round(len(idx) * 0.5))])
A = np.array(A)

# Fit the EXACT deployed model on the A half with frozen C=0.1
cal = LogisticRegression(C=C_A, class_weight="balanced", max_iter=2000, random_state=SEED)
cal.fit(L[A], y[A])
coef, intercept = cal.coef_, cal.intercept_
np.save(OUT / "calibrator_coef.npy", coef)
np.save(OUT / "calibrator_intercept.npy", intercept)

# Verify this reproduces the deployed full-set BA
pred = cal.predict(L).astype(int)
cm = np.bincount(y * 18 + pred, minlength=18 * 18).reshape(18, 18)
ba = float(
    np.mean(
        np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(18), where=cm.sum(1) > 0)[cm.sum(1) > 0]
    )
)
print(f"frozen C={C_A} coef={coef.shape} intercept={intercept.shape}")
print(f"frozen full-set BA={ba:.6f} (deployed meta full={meta['selected']['full']:.6f})")
print(f"coef[:3,:4]={coef[:3, :4]}")

manifest = {
    "method": "frozen_logreg_logprobs_class_weight_balanced_C_from_deployed_meta",
    "C": C_A,
    "fit_half": "matched-clean A half, seed 42, balanced split",
    "EPS": EPS,
    "sklearn_at_export": __import__("sklearn").__version__,
    "coef_file": "assets/outputs/calibrator_coef.npy",
    "intercept_file": "assets/outputs/calibrator_intercept.npy",
    "coef_shape": list(coef.shape),
    "full_ba": ba,
    "deployed_full_ba": meta["selected"]["full"],
    "note": "At inference, apply log(p+EPS) @ coef.T + intercept then argmax — NO inner CV, no re-fit.",
}
with open(OUT / "calibrator_frozen_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print("saved calibrator_frozen_manifest.json")
print("Experiment 37 complete.")
