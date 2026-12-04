#!/usr/bin/env python3
"""73_group_inference_robustness.py - How much of the Hungarian gain survives when
prompt groups are INFERRED from text instead of read from prompt_id?

test.csv has only (id, text) - no prompt_id. The one-per-prompt Hungarian assignment
requires groups. This test simulates the realistic setting on the 2699 OOF logits:
cluster passages by text similarity, then apply Hungarian only to inferred groups.

Compares:
  - oracle groups (true prompt_id) -> upper bound
  - inferred groups via TF-IDF cosine + average linkage -> realistic
  - partial corruption of oracle groups -> sensitivity curve
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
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
L = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
classes = json.loads((ROOT / "assets/inputs/oof_logits/classes.json").read_text())
assert classes == CLASSES
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
texts = train["text"].astype(str).tolist()
truth = train["prompt_id"].values
N = len(y)


def hungarian(Lg, groups, min_size=2, max_size=18):
    P = np.exp(Lg - Lg.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(Lg), -1, dtype=int)
    for idx in groups:
        idx = np.asarray(idx)
        if len(idx) < min_size or len(idx) > max_size:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba_with_fallback(Lg, groups):
    hp = hungarian(Lg, groups)
    pred = Lg.argmax(1).copy()
    mask = hp >= 0
    pred[mask] = hp[mask]
    return balanced_accuracy_score(y, pred), int(mask.sum())


oracle_groups = [np.where(truth == p)[0] for p in dict.fromkeys(truth)]
ba_oracle, no = ba_with_fallback(L, oracle_groups)
ba_arg = balanced_accuracy_score(y, L.argmax(1))
print(f"argmax={ba_arg:.6f} | oracle-group Hungarian={ba_oracle:.6f} (grouped rows {no}/{N})")

# ---- inferred groups via TF-IDF cosine + average linkage ----
print("TF-IDF features...")
vec_w = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2
)
vec_c = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=2
)
Xw = vec_w.fit_transform(texts)
Xc = vec_c.fit_transform(texts)
from scipy.sparse import hstack

X = hstack([Xw, Xc]).tocsr().astype(np.float32)
# cosine similarity
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
import scipy.sparse as sp

Xn = sp.diags(1.0 / norm) @ X
S = (Xn @ Xn.T).toarray()
np.fill_diagonal(S, 0)
D = 1.0 - S
D = (D + D.T) / 2
np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), method="average")
results = {}
for k in [150, 165, 180, 200]:  # cluster count near the true 150 prompts
    lab = fcluster(Z, k, criterion="maxclust")
    ig = [np.where(lab == c)[0] for c in np.unique(lab)]
    sizes = [len(g) for g in ig]
    ba, ngrp = ba_with_fallback(L, ig)
    results[f"inferred_k{k}"] = {
        "ba": float(ba),
        "grouped_rows": ngrp,
        "n_groups": len(ig),
        "size_min": int(min(sizes)),
        "size_max": int(max(sizes)),
        "n_size_2to18": int(sum(1 for s in sizes if 2 <= s <= 18)),
    }
    print(
        f"  inferred k={k}: BA={ba:.6f} grouped={ngrp}/{N} groups={len(ig)} size[{min(sizes)},{max(sizes)}]"
    )

# ---- sensitivity: corrupt a fraction of group assignments ----
rng = np.random.default_rng(42)
for frac in [0.1, 0.25, 0.5]:
    lab = truth.copy()
    nswap = int(frac * N)
    swap_idx = rng.choice(N, size=nswap, replace=False)
    for i in range(0, len(swap_idx) - 1, 2):
        lab[swap_idx[i]], lab[swap_idx[i + 1]] = lab[swap_idx[i + 1]], lab[swap_idx[i]]
    cg = [np.where(lab == p)[0] for p in dict.fromkeys(lab)]
    ba, ngrp = ba_with_fallback(L, cg)
    results[f"corrupt_{frac}"] = {"ba": float(ba), "grouped_rows": ngrp}
    print(f"  corrupt {frac:.0%} group labels: BA={ba:.6f}")

best_inf = max(v["ba"] for k, v in results.items() if k.startswith("inferred"))
meta = {
    "script": "73_group_inference_robustness.py",
    "split": "2699 OOF (second split)",
    "argmax": float(ba_arg),
    "oracle_hungarian": float(ba_oracle),
    "best_inferred_hungarian": float(best_inf),
    "results": results,
    "note": "test.csv has no prompt_id; groups must be inferred - this quantifies the transfer risk",
}
(OUT / "group_inference_robustness_meta.json").write_text(json.dumps(meta, indent=2))
print(f"\nbest inferred={best_inf:.6f} vs oracle={ba_oracle:.6f} (gap {best_inf - ba_oracle:+.6f})")
print("saved assets/outputs/group_inference_robustness_meta.json")
print("Experiment 73 complete.")
