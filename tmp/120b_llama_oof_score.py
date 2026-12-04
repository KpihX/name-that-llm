#!/usr/bin/env python3
"""120b - Score the leak-free folded-Llama OOF signal and integrate it into the
cross-fitted 6-signal stack. CPU only.

Protocole:
 - per-fold adapter chosen by exp119 matrix (never saw that fold's prompts)
 - features centered per prompt_id (all 18 models of a prompt are in one fold)
 - centered readout from that adapter's heads.pt -> logits (2699,18)
 - BA argmax, BA + Hungarian(oracle groups), BA + Hungarian(cross-fitted inferred groups)
 - blend with oof_stack_logits.npy: weight fit on 4 folds, applied to held-out 5th
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
fold_of = np.full(N, -1, int)
for k in range(5):
    z = np.load(D / (f"outer{k}") / "validation_features.npz", allow_pickle=True)
    fold_of[[id2row[i] for i in z["ids"].tolist()]] = k
adapter_of = {
    int(k): v for k, v in json.load(open(OUT / "fold_adapter_matrix.json"))["held_out"].items()
}
Lstack = np.load(OUT / "oof_stack_logits.npy")

# ---- assemble leak-free llama logits ----
Lll = np.full((N, K), np.nan)
for k in range(5):
    f = OUT / f"llama_oof_features_f{k}.npy"
    if not f.exists():
        print(f"MISSING {f.name} - run 120_llama_oof_extract.py first", flush=True)
        raise SystemExit(0)
    Z = np.load(f)
    rows = np.where(fold_of == k)[0]
    assert len(rows) == len(Z)
    # center per prompt (prompt groups are entirely inside one fold)
    Zc = Z.copy()
    for p in np.unique(g[rows]):
        m = np.where(g[rows] == p)[0]
        Zc[m] -= Zc[m].mean(0)
    h = torch_load = None
    import torch

    heads = torch.load(
        ROOT / "assets/inputs/dhruv_fold" / adapter_of[k] / "heads.pt",
        map_location="cpu",
        weights_only=False,
    )
    W = heads["centered.weight"].numpy().astype(np.float64)
    b = heads["centered.bias"].numpy().astype(np.float64)
    Lll[rows] = Zc.astype(np.float64) @ W.T + b
    print(f"fold{k} adapter={adapter_of[k]} n={len(rows)}", flush=True)
assert np.isfinite(Lll).all()


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


def hungarian(L, gr):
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


def ba_mixed(L, gr, yy):
    hp = hungarian(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(yy, pred))


def groups_local(lab):
    return [np.where(lab == c)[0] for c in np.unique(lab) if (lab == c).sum() >= 2]


oracle = [np.where(g == p)[0] for p in dict.fromkeys(g)]
print(
    f"LLAMA alone: argmax {balanced_accuracy_score(y, Lll.argmax(1)):.6f} | oracleH {ba_mixed(Lll, oracle, y):.6f}",
    flush=True,
)
print(
    f"STACK alone: argmax {balanced_accuracy_score(y, Lstack.argmax(1)):.6f} | oracleH {ba_mixed(Lstack, oracle, y):.6f}",
    flush=True,
)

# ---- inferred groups (cross-fitted method choice, label-free) ----
texts = train["text"].astype(str).tolist()
vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=40000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Rcw = normz(Xn.toarray()).astype(np.float32)
Eb = np.load(OUT / "embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Rsem = normz(Eb - Eb.mean(0)).astype(np.float32)
FEATS = {"tfidf": Rcw, "semantic": Rsem, "blend": np.hstack([Rcw, Rsem]).astype(np.float32)}
chosen = {}
for k in range(5):
    tr = np.where(fold_of != k)[0]
    ktr = max(2, round(len(tr) / 18))
    scores = {}
    for m, R in FEATS.items():
        lab = KMeans(n_clusters=ktr, n_init=3, max_iter=100, random_state=42).fit_predict(R[tr])
        scores[m] = ba_mixed(Lstack[tr], groups_local(lab), y[tr])
    chosen[k] = max(scores, key=lambda z: scores[z])
print("inferred-group method per fold:", chosen, flush=True)

# ---- blend: weight cross-fitted ----
WS = np.arange(0, 1.01, 0.1)
oof_pred = np.full(N, -1, dtype=int)
wchosen = {}
for k in range(5):
    tr = np.where(fold_of != k)[0]
    te = np.where(fold_of == k)[0]
    A = normz(Lstack)
    B = normz(Lll)
    best = None
    for w in WS:
        Lr = (1 - w) * A + w * B
        sc = ba_mixed(
            Lr[tr],
            groups_local(
                KMeans(
                    n_clusters=max(2, round(len(tr) / 18)), n_init=3, max_iter=100, random_state=42
                ).fit_predict(FEATS[chosen[k]][tr])
            ),
            y[tr],
        )
        if best is None or sc > best[1]:
            best = (w, sc)
    wchosen[k] = float(best[0])
    Lr = (1 - best[0]) * A + best[0] * B
    lab_all = KMeans(n_clusters=150, n_init=3, max_iter=100, random_state=42).fit_predict(
        FEATS[chosen[k]]
    )
    gr = groups_local(lab_all[te])
    hp = hungarian(Lr[te], gr)
    pr = Lr[te].argmax(1).copy()
    m = hp >= 0
    pr[m] = hp[m]
    oof_pred[te] = pr
    print(
        f"outer{k}: w={best[0]:.1f} trainBA={best[1]:.4f} heldBA={balanced_accuracy_score(y[te], pr):.6f}",
        flush=True,
    )

ba_inf = balanced_accuracy_score(y, oof_pred)
ba_or = ba_mixed((1 - 0.3) * normz(Lstack) + 0.3 * normz(Lll), oracle, y)
print(
    f"\nBLEND with cross-fitted inferred groups = {ba_inf:.6f} | >=0.765? {ba_inf >= 0.765}",
    flush=True,
)
print(f"BLEND oracle groups (w=0.3)           = {ba_or:.6f}", flush=True)
meta = {
    "script": "120b_llama_oof_score.py",
    "adapter_of": adapter_of,
    "w_chosen": wchosen,
    "llama_argmax": float(balanced_accuracy_score(y, Lll.argmax(1))),
    "llama_oracle_hung": float(ba_mixed(Lll, oracle, y)),
    "ba_inferred": float(ba_inf),
    "ba_oracle": float(ba_or),
    "ge_target": bool(ba_inf >= 0.765),
    "note": "folded Llama adapter never trained on its held-out fold; prompt-centered centered readout",
}
(OUT / "llama_oof_stack_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/llama_oof_stack_meta.json", flush=True)
