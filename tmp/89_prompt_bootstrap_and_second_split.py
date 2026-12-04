#!/usr/bin/env python3
"""89_prompt_bootstrap_and_second_split.py - Fix the bootstrap unit and test reproducibility.

A) PROMPT-LEVEL bootstrap (resample the 30 prompts, not 539 rows) on the 0.771 ensemble.
   Row-level bootstrap (exp88 G4) destroys the one-prompt/18-model structure; prompt-level
   is the correct resampling unit for prompt-grouped data.

B) SECOND SPLIT: apply the same center+plain EQUAL composition on the full 2699 OOF
   (lora24 center OOF + lora24 plain OOF + dariushafshar plain OOF), Hungarian per fold.
   This tests whether the composition principle generalizes beyond outer0.

Both are label-free / no tuning. Reports a corrected verdict.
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
tidx = train.set_index("id")
y_all = np.array([CLASSES.index(m) for m in train["model"]])
g_all = train["prompt_id"].values
N = len(train)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
ref = np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)[
    "ids"
].tolist()
ref_rows = np.array([tidx.index.get_loc(i) for i in ref])
y = y_all[ref_rows]
g = g_all[ref_rows]
groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]


def hung(L, gr):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def load(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    return (
        ids,
        F,
        Fc,
        r["center_coef"][pp],
        r["center_intercept"][pp],
        r["plain_coef"][pp],
        r["plain_intercept"][pp],
    )


i1, F1, Fc1, cc1, ci1, pc1, pi1 = load(ROOT / "assets/inputs/lora_heads/fold0")
i2, F2, Fc2, cc2, ci2, pc2, pi2 = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(i2)}
o = [pos[i] for i in i1]
F2 = F2[o]
Fc2 = Fc2[o]
Lcent = np.full((N, K), np.nan)
Lplain24 = np.full((N, K), np.nan)
fold_of = np.full(N, -1, dtype=int)
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / ("job_%d" % j) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows_ = np.array([id2row[i] for i in ids])
    Lcent[rows_] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, pp]
    Lplain24[rows_] = (F @ r["plain_coef"].T + r["plain_intercept"])[:, pp]
    fold_of[rows_] = j
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
S = [
    Fc1 @ cc1.T + ci1,
    Fc2 @ cc1.T + ci1,
    ((Fc1 + Fc2) / 2) @ ((cc1 + cc2) / 2).T + (ci1 + ci2) / 2,
    Lcent[ref_rows],
    Fc2 @ cc2.T + ci2,
]
PLAIN = [F1 @ pc1.T + pi1, F2 @ pc2.T + pi2, Loof[[id2row[i] for i in i1]], Lplain24[ref_rows]]
E = np.mean(S + PLAIN, axis=0)
pred = hung(E, groups)
point = balanced_accuracy_score(y, pred)
print(f"outer0 point = {point:.6f}")

# A) prompt-level bootstrap
prompt_ids = sorted(set(g))
rng = np.random.default_rng(42)
boots = []
for _ in range(3000):
    pick = rng.choice(prompt_ids, size=len(prompt_ids), replace=True)
    idx = np.concatenate([np.where(g == p)[0] for p in pick])
    boots.append(balanced_accuracy_score(y[idx], pred[idx]))
plo, phi = np.percentile(boots, [2.5, 97.5])
print(f"PROMPT-level bootstrap 95% = [{plo:.6f}, {phi:.6f}] (row-level was [0.7379,0.8050])")


# B) second split 2699: center+plain equal composition, Hungarian per fold
def ba2699(L):
    p = np.zeros(N, dtype=int)
    for f in range(5):
        ix = np.where(fold_of == f)[0]
        gi = g_all[ix]
        p[ix] = hung(L[ix], [np.where(gi == q)[0] for q in dict.fromkeys(gi)])
    return balanced_accuracy_score(y_all, p)


results = {}
results["center_only_2699"] = ba2699(Lcent)
results["plain_lora24_2699"] = ba2699(Lplain24)
results["plain_oof_2699"] = ba2699(Loof)
results["center_plus_2plain_2699"] = ba2699((Lcent + Lplain24 + Loof) / 3)
print("\n2699 second split (composition principle):")
for k, v in results.items():
    print(f"  {k:26s} {v:.6f}")

# verdict: composition should help on second split too
comp_gain = results["center_plus_2plain_2699"] - max(
    results["center_only_2699"], results["plain_oof_2699"]
)
print(f"\ncomposition gain on 2699 = {comp_gain:+.6f}")
all_gates = bool(point >= 0.765 and plo >= 0.765 and comp_gain > 0)
print(
    f"point>=0.765: {point >= 0.765} | prompt-boot-low>=0.765: {plo >= 0.765} | composition generalizes: {comp_gain > 0}"
)
print(f"ALL GATES (corrected bootstrap unit): {all_gates}")
meta = {
    "script": "89_prompt_bootstrap_and_second_split.py",
    "point": float(point),
    "prompt_bootstrap_ci": [float(plo), float(phi)],
    "row_bootstrap_ci": [0.7378988658881395, 0.8050383307597393],
    "second_split_2699": {k: float(v) for k, v in results.items()},
    "composition_gain_2699": float(comp_gain),
    "all_gates_corrected": all_gates,
    "note": "prompt-level bootstrap is the correct unit for prompt-grouped BA; 2699 tests composition reproducibility",
}
(OUT / "prompt_bootstrap_second_split_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/prompt_bootstrap_second_split_meta.json")
print("Experiment 89 complete.")
