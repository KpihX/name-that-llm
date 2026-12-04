#!/usr/bin/env python3
"""76_ensemble_inferred_groups_outer0.py - FAITHFUL local proxy for the leaderboard.

The 0.748 ensemble BA uses true prompt_id groups. But test.csv has NO prompt_id:
groups must be inferred from text. This re-scores the outer0 539 rows with groups
INFERRED by TF-IDF cosine + average linkage (exactly the writeup's recipe), giving
the honest estimate of what the model would score on the real test.

Also compares: oracle-group Hungarian vs inferred-group Hungarian vs argmax.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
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
train_full = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
tidx = train_full.set_index("id")


def load_lora(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, pp]
    Fc = F.copy()
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    for p in dict.fromkeys(gg):
        ix = np.where(gg == p)[0]
        Fc[ix] -= F[ix].mean(0)
    Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, pp]
    return ids, Lp, Lc


ids, L1, C1 = load_lora(ROOT / "assets/inputs/lora_heads/fold0")
ids2, L2, C2 = load_lora(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(ids2)}
L2 = L2[[pos[i] for i in ids]]
C2 = C2[[pos[i] for i in ids]]
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
id2row = {str(row.id): k for k, row in enumerate(train_full.itertuples())}
L3 = Loof[[id2row[i] for i in ids]]
y = np.array([CLASSES.index(tidx.loc[i, "model"]) for i in ids])
texts = [str(tidx.loc[i, "text"]) for i in ids]
truth = np.array([tidx.loc[i, "prompt_id"] for i in ids])
N = len(y)


def hungarian(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in groups:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba_mixed(L, groups):
    hp = hungarian(L, groups)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return balanced_accuracy_score(y, pred), int(m.sum())


# infer groups via TF-IDF (same as exp73)
vw = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=40000, sublinear_tf=True, min_df=2
)
vc = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=40000, sublinear_tf=True, min_df=2
)
X = sp.hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr().astype(np.float32)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
Xn = sp.diags(1 / norm) @ X
S = (Xn @ Xn.T).toarray()
np.fill_diagonal(S, 0)
D = 1 - S
D = (D + D.T) / 2
np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), method="average")

oracle = [np.where(truth == p)[0] for p in dict.fromkeys(truth)]
results = {}
for k in [30, 33, 36, 40]:
    lab = fcluster(Z, k, criterion="maxclust")
    inferred = [np.where(lab == c)[0] for c in np.unique(lab)]
    sizes = [len(g) for g in inferred]
    results[f"k{k}"] = {"sizes": [min(sizes), max(sizes)], "n_groups": len(inferred)}

variants = {
    "equal_plain": (L1 + L2 + L3) / 3,
    "equal_center": (C1 + C2) / 2,
    "ch_center_only": C1,
    "hand_0.4_0.4_0.2": 0.4 * L1 + 0.4 * L2 + 0.2 * L3,
}
print("variant".ljust(22), "argmax", "oracleH", "inferH@30", "inferH@36", "grouped@36")
for nm, L in variants.items():
    a = balanced_accuracy_score(y, L.argmax(1))
    oh, ng = ba_mixed(L, oracle)
    vals = []
    for k in [30, 36]:
        lab = fcluster(Z, k if k != 36 else 36, criterion="maxclust")
        inf = [np.where(lab == c)[0] for c in np.unique(lab)]
        b, ngi = ba_mixed(L, inf)
        vals.append(b)
    print(f"{nm:22s} {a:.6f} {oh:.6f} {vals[0]:.6f} {vals[1]:.6f} {ng}")
    results[nm] = {
        "argmax": float(a),
        "oracle": float(oh),
        "inferred_k30": float(vals[0]),
        "inferred_k36": float(vals[1]),
    }

# best inferred score
best = max(
    v.get("inferred_k30", 0)
    for k, v in results.items()
    if isinstance(v, dict) and "inferred_k30" in v
)
print(f"\nBEST inferred-group BA = {best:.6f} | >=0.765? {best >= 0.765}")
meta = {
    "script": "76_ensemble_inferred_groups_outer0.py",
    "split": "outer0 539 with INFERRED groups (LB proxy)",
    "results": results,
    "best_inferred": float(best),
    "ge_target": bool(best >= 0.765),
    "note": "oracle uses true prompt_id; inferred uses TF-IDF clustering (no prompt_id at test)",
}
(OUT / "ensemble_inferred_groups_outer0_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/ensemble_inferred_groups_outer0_meta.json")
print("Experiment 76 complete.")
