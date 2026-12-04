#!/usr/bin/env python3
"""135 - Assemble shadowes 5-fold OOF component logits and evaluate each in k=2.
16 components per fold, row_id 0..2688 -> full 2699 OOF coverage. Check alignment by
row_id against train order, standalone k=2 BA, and additive gain to current best gate.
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
SD = ROOT / "assets/inputs/new_oof3/ntl_oof"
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
N = len(train)
g = train["prompt_id"].values
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2_ba(L, nseed=20):
    a = []
    for sd in range(nseed):
        rng = np.random.default_rng(sd)
        sel = []
        for idx in groups:
            sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
        sel = np.array(sel)
        a.append(balanced_accuracy_score(y[sel], L[sel].argmax(1)))
    return float(np.mean(a))


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


# assemble
final = np.full((N, K), np.nan)
comp = {}
names = None
for f in range(5):
    d = np.load(SD / f"oof_fold_{f}.npz", allow_pickle=True)
    rid = d["row_id"].astype(int)
    names = [str(x) for x in d["component_names"].tolist()]
    final[rid] = d["final_logits"]
    for j, nm in enumerate(names):
        if nm not in comp:
            comp[nm] = np.full((N, K), np.nan)
        comp[nm][rid] = d["component_logits"][j]
print("coverage final", np.isfinite(final).all(), "components", len(comp), flush=True)
print("component names", names, flush=True)
assert np.isfinite(final).all()

res = {}
print(
    f"FINAL shadowes: full={balanced_accuracy_score(y, final.argmax(1)):.4f} k2={k2_ba(final):.4f}",
    flush=True,
)
res["FINAL"] = {"k2": k2_ba(final)}
for nm, L in comp.items():
    if not np.isfinite(L).all():
        continue
    b = k2_ba(L)
    fa = balanced_accuracy_score(y, L.argmax(1))
    res[nm] = {"k2": b, "full": float(fa)}
    print(f"  {nm:16s} full={fa:.4f} k2={b:.4f}", flush=True)


# additive to current best gate base (rebuild C24/MIS/MB/L3/Q14/Q8)
def load_csv(path):
    d = pd.read_csv(path)
    cols = list(d.columns)
    P = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None))
    if any(x is None for x in cmap):
        return None
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-10, 1))


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
MIS = load_csv(ROOT / "assets/inputs/new_oof/oof_mistral7b.csv")
MB = np.load(OUT / "modernbert_oof_logits.npy").astype(float)
L3 = load_csv(ROOT / "assets/inputs/new_oof2/oof_llama3_8b_lora.csv")
Q14 = load_csv(ROOT / "assets/inputs/new_oof2/oof_qwen3_14b_lora.csv")
base = (
    normz(C24) * 0.20
    + normz(MIS) * 0.14
    + normz(MB) * 0.10
    + normz(L3) * 0.12
    + normz(Q14) * 0.04
    + normz(np.load(U / "lora_oof_logits.npy")) * 0.02
)
print(f"\nBASE k2={k2_ba(base):.4f}", flush=True)
for nm in ["FINAL"] + names:
    L = final if nm == "FINAL" else comp[nm]
    if not np.isfinite(L).all():
        continue
    corr = float(np.corrcoef(normz(L).ravel(), base.ravel())[0, 1])
    for w in [0.15, 0.3]:
        bl = (1 - w) * base + w * normz(L)
        print(f"  +{nm:16s} w={w:.2f} k2={k2_ba(bl):.4f} corr={corr:.3f}", flush=True)
    res[nm]["corr"] = corr
json.dump(res, open(OUT / "shadowes_eval_meta.json", "w"), indent=2)
print("saved", flush=True)
