#!/usr/bin/env python3
"""101_content_word_clustering.py - Close the inferred-group gap with the writeup's exact
recipe: CONTENT-WORD TF-IDF (stop words removed) so similarity clusters by TOPIC (same prompt)
instead of STYLE (same model). Then apply the constrained post-processing (split groups >18,
merge singletons) that gave 0.7557 with full TF-IDF.

Also try: mean-centred semantic embeddings (writeup's GLM-4 equivalent) combined with content TF-IDF.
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

# content-word TF-IDF (stop words removed)
vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=80000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xwn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Scw = (Xwn @ Xwn.T).toarray()
np.fill_diagonal(Scw, 0)

# mean-centred semantic embeddings (writeup style)
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Ec = Eb - Eb.mean(0, keepdims=True)
Ec = Ec / (np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9)
Ssem = Ec @ Ec.T
np.fill_diagonal(Ssem, 0)


def agglomerative(Sim, k):
    Dm = np.clip(1 - Sim, 0, None)
    Dm = (Dm + Dm.T) / 2
    np.fill_diagonal(Dm, 0)
    Z = linkage(squareform(Dm, checks=False), method="average")
    lab = fcluster(Z, k, criterion="maxclust")
    return [np.where(lab == c)[0] for c in np.unique(lab)]


def constrained(gr, Sim, maxsz=18, minsz=2):
    out = []
    for gp in gr:
        gp = list(gp)
        while len(gp) > maxsz:
            sub = Sim[np.ix_(gp, gp)]
            Z = linkage(squareform(np.clip(1 - sub, 0, 2), checks=False), method="average")
            lab = fcluster(Z, 2, criterion="maxclust")
            out.append(np.array(gp)[lab == 1])
            gp = np.array(gp)[lab == 2].tolist()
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


results = {}
sims = {"content_tfidf": Scw, "semantic_centred": Ssem, "blend": 0.5 * Scw + 0.5 * Ssem}
for sname, Sim in sims.items():
    for k in [140, 150, 160, 170]:
        gr = agglomerative(Sim, k)
        b_raw = ba_mixed(Lstack, gr)
        gc = constrained(gr, Sim)
        b_c = ba_mixed(Lstack, gc)
        sizes = [len(x) for x in gc]
        results[f"{sname}_k{k}_raw"] = float(b_raw)
        results[f"{sname}_k{k}_constrained"] = float(b_c)
        print(
            f"{sname} k={k}: raw={b_raw:.6f} constrained={b_c:.6f} groups={len(gc)} size[{min(sizes)},{max(sizes)}]"
        )

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST={bestk}={best:.6f} >=0.765? {best >= 0.765} oracle={oracle:.6f}")
meta = {
    "script": "101_content_word_clustering.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "content-word TF-IDF + mean-centred semantics + constrained groups, label-free",
}
(OUT / "content_word_clustering_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/content_word_clustering_meta.json")
print("Experiment 101 complete.")
