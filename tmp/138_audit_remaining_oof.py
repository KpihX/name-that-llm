#!/usr/bin/env python3
"""138 - Mine remaining Nov-12/16 OOF artifacts with BOTH mandatory filters:
(F1) outer0 accuracy < 0.75 (leak-free)  (F2) correlation < 0.88 to current gate (additive).
Artifacts: exp020 linear/modernbert, exp005, gougou 4b/9b, shadowes(reject reference), menc.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
D2 = ROOT / "assets/inputs/new_oof2"
D3 = ROOT / "assets/inputs/new_oof4"
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


def load_csv(path):
    if not Path(path).exists():
        return None
    d = pd.read_csv(path)
    cols = list(d.columns)
    P = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c, "prob_" + c] if x in cols), None))
    if any(x is None for x in cmap):
        return None
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-10, 1)) if np.isfinite(P).all() else None


z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True

# current gate base (exp134 ALL_FULL mean weights)
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
D1 = ROOT / "assets/inputs/new_oof"
SIG = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "LGB": load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv"),
}
W = {
    "U": 0.021,
    "C24": 0.203,
    "MIS": 0.140,
    "MB": 0.105,
    "L3": 0.117,
    "Q14": 0.038,
    "Q8": 0.173,
    "LGB": 0.093,
}
base = sum(w * normz(SIG[k]) for k, w in W.items())

cands = {
    "exp020_linear": D2 / "exp020_offsets_blend_linear_oof.csv",
    "exp020_mb": D2 / "exp020_offsets_blend_modernbert_oof.csv",
    "exp005": D2 / "oof_preds.parquet",
    "gougou_4b": D2 / "oof_4b.csv",
    "lgbm_r005": D2 / "lgbm_r005_oof_proba.csv",
    "kirito_shadow": None,
}
# add shadowes as reference (should FAIL F1)
sd = ROOT / "assets/inputs/new_oof3/ntl_oof"
ref = np.full((N, K), np.nan)
for f in range(5):
    dd = np.load(sd / f"oof_fold_{f}.npz", allow_pickle=True)
    ref[dd["row_id"].astype(int)] = dd["final_logits"]

res = {}


def audit(name, L):
    if L is None or not np.isfinite(L).all():
        print(f"{name:22s} SKIP (missing/nonfinite)")
        return
    a0 = (L[m0].argmax(1) == y[m0]).mean()
    a1 = (L[~m0].argmax(1) == y[~m0]).mean()
    cov = np.isfinite(L).all(1).sum()
    valid_rows = np.isfinite(L).all(1) & np.isfinite(base).all(1)
    corr = float(np.corrcoef(normz(L[valid_rows]).ravel(), base[valid_rows].ravel())[0, 1])
    f1 = a0 < 0.75
    f2 = corr < 0.88
    print(
        f"{name:22s} cov={cov:4d} outer0={a0:.4f} rest={a1:.4f} corr={corr:.3f} F1={'PASS' if f1 else 'FAIL'} F2={'PASS' if f2 else 'FAIL'} {'>>> SURVIVOR' if f1 and f2 else ''}"
    )
    res[name] = {
        "cov": int(cov),
        "outer0": float(a0),
        "rest": float(a1),
        "corr": corr,
        "F1": bool(f1),
        "F2": bool(f2),
    }


for name, path in cands.items():
    if path is None:
        continue
    if str(path).endswith(".parquet"):
        if not path.exists():
            print(f"{name:22s} SKIP")
            continue
        d = pd.read_parquet(path)
        print(name, "parquet cols", list(d.columns)[:8])
        continue
    audit(name, load_csv(path))
audit("shadowes_REF", ref)
json.dump(res, open(OUT / "remaining_oof_audit_meta.json", "w"), indent=2)
print("saved", flush=True)
