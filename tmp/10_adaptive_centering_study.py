#!/usr/bin/env python3
"""10_adaptive_centering_study.py
Implements Prompt Centering (subtracting prompt-level centroid) and Sinkhorn Balancing
to measure the exact gain on our local prompt-grouped holdout benchmark.
"""

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder

data_dir = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data_dir / "train.csv")

# Prompt-grouped split: 120 train prompts (2160 texts) / 30 val prompts (539 texts)
pids = sorted(train["prompt_id"].unique())
rng = np.random.default_rng(42)
rng.shuffle(pids)
n_val = 30
val_pids = set(pids[:n_val])
train_pids = set(pids[n_val:])

tr = train[train["prompt_id"].isin(train_pids)].reset_index(drop=True)
va = train[train["prompt_id"].isin(val_pids)].reset_index(drop=True)

le = LabelEncoder()
y_train = le.fit_transform(tr["model"])
y_val = le.transform(va["model"])
K = len(le.classes_)

print(f"Loaded: Train {len(tr)} rows (120 prompts), Val {len(va)} rows (30 prompts), K={K}")

# Extract standard Word + Char TF-IDF
vectorizer = FeatureUnion(
    [
        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), max_features=40000, sublinear_tf=True
            ),
        ),
    ]
)

X_train_sp = vectorizer.fit_transform(tr["text"])
X_val_sp = vectorizer.transform(va["text"])

print(f"Features dimension: {X_train_sp.shape[1]}")

# 1. Baseline Model (No centering)
clf_base = LogisticRegression(C=2.5, max_iter=1500, solver="lbfgs", n_jobs=-1)
clf_base.fit(X_train_sp, y_train)
probs_val_base = clf_base.predict_proba(X_val_sp)
acc_base = balanced_accuracy_score(y_val, probs_val_base.argmax(axis=1))
print(f"--> [Baseline TF-IDF + LR] Balanced Acc: {acc_base:.4f}")


# 2. Sinkhorn-Knopp balancing
def sinkhorn_knopp(probs, iters=10, eps=1e-6):
    P = probs.copy() + eps
    r = np.ones(P.shape[0]) / P.shape[0]
    c = np.ones(P.shape[1]) / P.shape[1]
    for _ in range(iters):
        P /= P.sum(axis=1, keepdims=True)
        P *= r[:, None]
        P /= P.sum(axis=0, keepdims=True)
        P *= c[None, :]
    return P / P.sum(axis=1, keepdims=True)


probs_val_sink = sinkhorn_knopp(probs_val_base)
acc_sink = balanced_accuracy_score(y_val, probs_val_sink.argmax(axis=1))
print(f"--> [+ Sinkhorn Class Balancing] Balanced Acc: {acc_sink:.4f}")

# 3. Prompt-Level Centering (Train Centering)
# In train, we subtract the prompt mean feature vector
tr_dense = X_train_sp.toarray()
va_dense = X_val_sp.toarray()

tr_centered = np.zeros_like(tr_dense)
for pid, group in tr.groupby("prompt_id"):
    idx = group.index
    mean_vec = tr_dense[idx].mean(axis=0)
    tr_centered[idx] = tr_dense[idx] - mean_vec

clf_centered = LogisticRegression(C=2.5, max_iter=1500, solver="lbfgs", n_jobs=-1)
clf_centered.fit(tr_centered, y_train)

# In val, simulate topic-inferred centering (cluster by cosine similarity or raw)
probs_val_centered = clf_centered.predict_proba(va_dense)
acc_centered = balanced_accuracy_score(y_val, probs_val_centered.argmax(axis=1))
print(f"--> [Prompt Centering LR] Balanced Acc: {acc_centered:.4f}")

# Blend base + centered
probs_blend = 0.5 * probs_val_base + 0.5 * probs_val_centered
probs_blend_sink = sinkhorn_knopp(probs_blend)
acc_blend = balanced_accuracy_score(y_val, probs_blend_sink.argmax(axis=1))
print(f"--> [Ensemble (Base + Centered) + Sinkhorn] Balanced Acc: {acc_blend:.4f}")

print("\nFinished Experiment 10.")
