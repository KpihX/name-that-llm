#!/usr/bin/env python3
"""146 - Evaluate the last 2 unevaluated artifacts THROUGH the blocking guard (exp144).
1) dariushafshar style_features.csv (26 numeric style features, 2699 rows) -> OOF LR readout
2) lgbm_r005_oof_raw.parquet (2699x18 OOF probs)
Both pass through guarded_accept(): F1 outer0<0.75 HARD reject, F2 corr<0.88, F3 gain>+0.005.
"""

import warnings

warnings.filterwarnings("ignore")
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
sys.path.insert(0, str(ROOT / "tmp"))
# reuse guard definitions by importing (it builds base + guard at import)
import importlib.util

spec = importlib.util.spec_from_file_location("g", ROOT / "tmp/144_gate_guarded.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
guarded_accept = g.guarded_accept
N = g.N
K = g.K
y = g.y
id2row = g.id2row
train = g.train

CLASSES = g.CLASSES
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")

# --- candidate 1: style features OOF LR readout ---
d = pd.read_csv(ROOT / "assets/inputs/new_oof4/style_features.csv")
feat = [c for c in d.columns if c not in ["id", "prompt_id", "model"]]
X = np.full((N, len(feat)), np.nan)
ids = d["id"].astype(str).values
for i in range(len(d)):
    X[id2row[ids[i]]] = d[feat].iloc[i].values
S = np.full((N, K), np.nan)
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(
        sc.transform(X[tr]), y[tr]
    )
    S[te] = m.predict_log_proba(sc.transform(X[te]))
print(f"STYLE FEATURES full BA={balanced_accuracy_score(y, S.argmax(1)):.4f}", flush=True)
r = guarded_accept("style_features", S)
print("GUARD style_features:", r, flush=True)

# --- candidate 2: lgbm raw OOF probs ---
p = ROOT / "assets/inputs/new_oof2/lgbm_r005_oof_raw.parquet"
d = pd.read_parquet(p)
P = np.full((N, K), np.nan)
ids = d["id"].astype(str).values
for i in range(len(d)):
    P[id2row[ids[i]]] = d[CLASSES].iloc[i].values
L = np.log(np.clip(P, 1e-10, 1))
print(f"LGBM RAW full BA={balanced_accuracy_score(y, L.argmax(1)):.4f}", flush=True)
r2 = guarded_accept("lgbm_raw", L)
print("GUARD lgbm_raw:", r2, flush=True)

json.dump(
    {
        "style_features": {
            "full_ba": float(balanced_accuracy_score(y, S.argmax(1))),
            "guard": r[1],
            "diag": r[2],
        },
        "lgbm_raw": {
            "full_ba": float(balanced_accuracy_score(y, L.argmax(1))),
            "guard": r2[1],
            "diag": r2[2],
        },
    },
    open(OUT / "last_artifacts_guard_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
