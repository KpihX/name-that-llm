#!/usr/bin/env python3
"""94_utkarsh_oof_signal.py - New two-stage LoRA OOF signal (utkarsh v3) on the 2699 split.
two-stage = trained on a public pool first, so stronger base than plain lora24.
Also tfidf_oof_scores. Combine with lora24 center OOF + dariushafshar + atlas S.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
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
groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
L = {}
for name in ["lora_oof_logits", "tfidf_oof_scores"]:
    A = np.load(U / (name + ".npy"))
    print(name, A.shape, A.dtype, "min", float(A.min()), "max", float(A.max()))
    L[name] = A.astype(float)
folds = np.load(U / "folds.npy")
print("folds", np.bincount(folds))
# infer class order: try cfg.json / blend.json
for f in ["cfg.json", "blend.json"]:
    print(f, (U / f).read_text()[:600])


def hung(X, gr):
    P = np.exp(X - X.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(X), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba(X, gr):
    return float(balanced_accuracy_score(y, hung(X, gr)))


res = {}
for name, X in L.items():
    if X.shape == (N, K):
        res[name + "_argmax"] = float(balanced_accuracy_score(y, X.argmax(1)))
        res[name + "_hung"] = ba(X, groups)
# lora24 center OOF + dariush
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx_ for tidx_ in [train.set_index("id").loc[i, "prompt_id"] for i in ids]])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
LOOF = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
# atlas S aligned
df = pd.read_parquet(ROOT / "assets/inputs/atlas/oof_all.parquet")
Sa = np.full((N, K), np.nan)
Sa[np.array([id2row[i] for i in df["id"].astype(str)])] = np.column_stack(
    [df[f"S_{c}"].values for c in CLASSES]
)


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


res["C24_hung"] = ba(C24, groups)
res["dariush_hung"] = ba(LOOF, groups)
res["ens_C24+oof"] = ba((normz(C24) + normz(LOOF)) / 2, groups)
if L["lora_oof_logits"].shape == (N, K):
    Uu = L["lora_oof_logits"]
    res["ens_U+C24+oof"] = ba((normz(Uu) + normz(C24) + normz(LOOF)) / 3, groups)
    res["ens_U+S+C24+oof"] = ba((normz(Uu) + normz(Sa) + normz(C24) + normz(LOOF)) / 4, groups)
    res["ens_U+S"] = ba((normz(Uu) + normz(Sa)) / 2, groups)
print("\n=== 2699 OOF ===")
for k, v in res.items():
    print(f"  {k:24s} {v:.6f}")
best = max(res.values())
print(f"\nBEST={best:.6f} >=0.765? {best >= 0.765}")
meta = {
    "script": "94_utkarsh_oof_signal.py",
    "split": "2699 OOF",
    "results": res,
    "best": float(best),
    "ge_target": bool(best >= 0.765),
}
(OUT / "utkarsh_oof_signal_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/utkarsh_oof_signal_meta.json")
print("Experiment 94 complete.")
