#!/usr/bin/env python3
"""72_hungarian_rectangular.py - FIX a bug in the Hungarian assignment.

Previously: for a prompt group of 17 rows, cols = arange(18)[:17] = models 0..16,
arbitrarily forbidding models 16/17 from being predicted. But we don't know which
model is missing. scipy.optimize.linear_sum_assignment supports RECTANGULAR cost
matrices: a 17x18 matrix picks the 17 best columns, letting the optimizer decide
which model is absent. This is strictly more correct and may raise BA.

Compare truncated (old) vs rectangular (new) on:
 - 2699-row OOF logits, all 5 folds + aggregate
 - 539 outer0 fold (claude-head center readout + ensemble)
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


def hungarian(L, groups, mode="rect"):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    C = -np.log(np.clip(P, 1e-12, 1))
    out = np.zeros(len(L), dtype=int)
    for idx in groups:
        if mode == "trunc":
            cols = np.arange(K)[: len(idx)]
            sub = C[np.ix_(idx, cols)]
            rr, cc = linear_sum_assignment(sub)
            for a, b in zip(rr, cc):
                out[idx[a]] = cols[b]
        else:  # rect: full K columns, optimizer picks which to omit
            sub = C[np.ix_(idx, np.arange(K))]
            rr, cc = linear_sum_assignment(sub)  # shape len(idx) x K -> picks len(idx) cols
            for a, b in zip(rr, cc):
                out[idx[a]] = b
    return out


# ---- 2699 OOF ----
L = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
fold = np.load(ROOT / "assets/inputs/oof_logits/fold_runB_lucasboesen_lora24_s7.npy").astype(int)
classes_oof = json.loads((ROOT / "assets/inputs/oof_logits/classes.json").read_text())
assert classes_oof == CLASSES
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
groups_all = [np.where(g == p)[0] for p in dict.fromkeys(g)]
sizes = [len(x) for x in groups_all]
print(
    f"OOF group sizes: {sorted(set(sizes))} (n_prompts={len(sizes)}, incomplete={sum(1 for s in sizes if s < K)})"
)

results = {}
for mode in ["trunc", "rect"]:
    ba = balanced_accuracy_score(y, hungarian(L, groups_all, mode))
    results[f"ooffull_{mode}"] = float(ba)
    print(f"OOF full 2699  {mode:6s}: {ba:.6f}")
    for f in sorted(set(fold)):
        ix = np.where(fold == f)[0]
        gi = g[ix]
        gr = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
        b = balanced_accuracy_score(y[ix], hungarian(L[ix], gr, mode))
        results[f"oof{f}_{mode}"] = float(b)
        print(f"  fold{f} {mode:6s}: {b:.6f}")

# ---- 539 outer0 with claude-head center readout + ensemble ----
train_idx = train.set_index("id")
z = np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)
ids = z["ids"].tolist()
F = z["features"].astype(float)
r = np.load(ROOT / "assets/inputs/lora_heads/fold0/readouts.npz", allow_pickle=True)
perm = [list(r["classes"]).index(c) for c in CLASSES]
yc = np.array([CLASSES.index(train_idx.loc[i, "model"]) for i in ids])
gc = np.array([train_idx.loc[i, "prompt_id"] for i in ids])
groups_c = [np.where(gc == p)[0] for p in dict.fromkeys(gc)]
Fc = F.copy()
for idx in groups_c:
    Fc[idx] -= F[idx].mean(0)
Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
for mode in ["trunc", "rect"]:
    ba = balanced_accuracy_score(yc, hungarian(Lc, groups_c, mode))
    results[f"outer0_center_{mode}"] = float(ba)
    print(f"outer0 center {mode:6s}: {ba:.6f}")


# best backbone ensemble from exp69 (0.4/0.4/0.2)
def load_lora(base):
    zz = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ii, FF = zz["ids"].tolist(), zz["features"].astype(float)
    rr = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(rr["classes"]).index(c) for c in CLASSES]
    return ii, (FF @ rr["plain_coef"].T + rr["plain_intercept"])[:, pp]


i1, L1 = load_lora(ROOT / "assets/inputs/lora_heads/fold0")
i2, L2 = load_lora(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(i2)}
L2 = L2[[pos[i] for i in i1]]
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
id2pos = {
    str(row.id): k
    for k, row in enumerate(
        pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").itertuples()
    )
}
L3 = Loof[[id2pos[i] for i in i1]]
Lens = 0.4 * L1 + 0.4 * L2 + 0.2 * L3
for mode in ["trunc", "rect"]:
    ba = balanced_accuracy_score(yc, hungarian(Lens, groups_c, mode))
    results[f"outer0_ensemble_{mode}"] = float(ba)
    print(f"outer0 ens0.4 {mode:6s}: {ba:.6f}")

diffs = [
    results[f"ooffull_rect"] - results[f"ooffull_trunc"],
    results[f"outer0_center_rect"] - results[f"outer0_center_trunc"],
]
print(f"\nrect - trunc deltas: OOF {diffs[0]:+.6f}, outer0_center {diffs[1]:+.6f}")
meta = {
    "script": "72_hungarian_rectangular.py",
    "bug": "truncated cols arange(K)[:len(idx)] forbids high-index models for 17-row prompts",
    "fix": "rectangular cost len(idx) x K lets optimizer pick which model is absent",
    "results": results,
    "rect_better": all(d > 0 for d in diffs),
}
(OUT / "hungarian_rectangular_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/hungarian_rectangular_meta.json")
print("Experiment 72 complete.")
