#!/usr/bin/env python3
"""103_em_group_refinement.py - EM-style transductive refinement of inferred groups.

Best inferred-group result so far: exp101 blend k=140 constrained -> 0.762411 (target 0.765).
Start from that clustering, then ITERATE:
  E-step: run Hungarian within each group -> predicted model per row.
  M-step: for each row whose group has a model conflict, move it to a group where its
          predicted model is MISSING and whose text is most similar (constraint: groups stay
          size 2-18, at most one row per predicted model).
Uses only predicted labels (transductive, label-free) + the 18-models-per-prompt structure.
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
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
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
texts = train["text"].astype(str).tolist()
Lstack = np.load(OUT / "oof_stack_logits.npy")


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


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


def ba_mixed(L, gr):
    hp = hung(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(y, pred))


oracle = ba_mixed(Lstack, [np.where(g == p)[0] for p in dict.fromkeys(g)])
print(f"oracle={oracle:.6f}")

# combined similarity (as exp101 best)
vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=80000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Scw = (Xn @ Xn.T).toarray()
np.fill_diagonal(Scw, 0)
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Ec = normz(Eb - Eb.mean(0))
Ssem = Ec @ Ec.T
np.fill_diagonal(Ssem, 0)
Sim = 0.5 * Scw + 0.5 * Ssem


def agglomerative(Sim, k):
    Dm = np.clip(1 - Sim, 0, None)
    Dm = (Dm + Dm.T) / 2
    np.fill_diagonal(Dm, 0)
    return [
        np.where(
            fcluster(
                linkage(squareform(Dm, checks=False), method="average"), k, criterion="maxclust"
            )
            == c
        )[0]
        for c in range(1, k + 1)
    ]


def constrained(gr, Sim, maxsz=18, minsz=2):
    out = []
    for gp in gr:
        gp = list(gp)
        while len(gp) > maxsz:
            sub = Sim[np.ix_(gp, gp)]
            lab = fcluster(
                linkage(squareform(np.clip(1 - sub, 0, 2), checks=False), method="average"),
                2,
                criterion="maxclust",
            )
            a = np.array(gp)[lab == 1]
            b = np.array(gp)[lab == 2]
            if len(a) == 0 or len(b) == 0:
                break
            out.append(a)
            gp = b.tolist()
        if len(gp) == 0:
            continue
        if len(gp) >= minsz:
            out.append(np.array(gp))
        else:
            i = gp[0]
            bestg = None
            bestsc = -1
            for j, gg in enumerate(out):
                if len(gg) >= maxsz:
                    continue
                sc = Sim[i, gg].max()
                if sc > bestsc:
                    bestsc, bestg = sc, j
            if bestg is not None:
                out[bestg] = np.concatenate([out[bestg], [i]])
            else:
                out.append(np.array(gp))
    return out


# initial groups: blend k=140 constrained (best from exp101)
gr0 = constrained(agglomerative(Sim, 140), Sim)
print(f"initial groups={len(gr0)} BA={ba_mixed(Lstack, gr0):.6f}")
pred_arg = Lstack.argmax(1)

results = {"iter0": float(ba_mixed(Lstack, gr0))}
for it in range(1, 6):
    # E-step: Hungarian assignment per group
    hp = hung(Lstack, gr0)
    # identify conflicts: rows where hung pred == argmax pred, group has duplicate hung models
    new = [np.array(x) for x in gr0]
    changed = 0
    # build group->set of hung models
    for gi, grp in enumerate(new):
        seen = {}
        for i in grp:
            m = hp[i]
            if m in seen:
                # try to move i to another group missing m and with high text sim
                bestg = None
                bestsc = -1
                besti = None
                for gj, grp2 in enumerate(new):
                    if gj == gi or len(grp2) >= 18:
                        continue
                    if m in set(hp[j] for j in grp2):
                        continue
                    sc = Sim[i, grp2].max()
                    if sc > bestsc:
                        bestsc, bestg = sc, gj
                if bestg is not None:
                    new[gi] = np.array([j for j in new[gi] if j != i])
                    new[bestg] = np.concatenate([new[bestg], [i]])
                    changed += 1
            else:
                seen[m] = i
    new = [x for x in new if len(x) >= 2]
    b = ba_mixed(Lstack, new)
    results[f"iter{it}"] = float(b)
    print(f"iter{it}: groups={len(new)} moved={changed} BA={b:.6f}")
    gr0 = new
    if changed == 0:
        break

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST={bestk}={best:.6f} >=0.765? {best >= 0.765} oracle={oracle:.6f}")
meta = {
    "script": "103_em_group_refinement.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "EM-style transductive group refinement enforcing one-predicted-model-per-group",
}
(OUT / "em_group_refinement_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/em_group_refinement_meta.json")
print("Experiment 103 complete.")
