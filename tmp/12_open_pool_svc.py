#!/usr/bin/env python3
"""12_open_pool_svc.py - Train SVC on the public Open Pool (190k passages)
and evaluate on the official prompt-grouped holdout (30 disjoint prompts).
"""

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

data_dir = Path("assets/inputs/name-that-llm")
pool_dir = Path("assets/inputs/open_pool")

train = pd.read_csv(data_dir / "train.csv")
pool = pd.read_parquet(pool_dir / "ntl_open_pool.parquet")

print(f"Official train: {len(train)} rows | Pool: {len(pool)} rows")
print(f"Pool columns: {pool.columns.tolist()}")
print(
    f"Pool flag_train_prompt_regen: {pool['flag_train_prompt_regen'].value_counts().to_dict() if 'flag_train_prompt_regen' in pool.columns else 'missing'}"
)

pool = (
    pool[~pool["flag_train_prompt_regen"].astype(bool)]
    if "flag_train_prompt_regen" in pool.columns
    else pool
)
print(f"Pool after filter: {len(pool)} rows")

if len(pool) > 50000:
    pool = pool.groupby("model", group_keys=False).sample(frac=50000 / len(pool), random_state=42)
    print(f"Pool subsampled: {len(pool)} rows")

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

pool_labels = le.transform(pool["model"])
print(f"Train official: {len(tr)} | Val official: {len(va)} | Pool: {len(pool)} | K={K}")

char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000, sublinear_tf=True
)
word_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
)

print("Fitting vectorizers on official train...")
X_tr_char = char_vec.fit_transform(tr["text"])
X_tr_word = word_vec.fit_transform(tr["text"])

print("Transforming pool and val...")
X_pool_char = char_vec.transform(pool["text"])
X_pool_word = word_vec.transform(pool["text"])
X_va_char = char_vec.transform(va["text"])
X_va_word = word_vec.transform(va["text"])

X_pool = hstack([X_pool_char, X_pool_word]).tocsr()
X_va = hstack([X_va_char, X_va_word]).tocsr()
X_tr_official = hstack([X_tr_char, X_tr_word]).tocsr()

print(f"Pool features: {X_pool.shape} | Val features: {X_va.shape}")

print("\n=== A) SGD on official train only ===")
svc_a = SGDClassifier(
    loss="modified_huber", alpha=1e-4, max_iter=8, tol=1e-3, random_state=42, n_jobs=-1
)
svc_a.fit(X_tr_official, y_train)
p_a = svc_a.predict_proba(X_va)
print(f"Balanced Acc: {balanced_accuracy_score(y_val, p_a.argmax(axis=1)):.4f}")

print("\n=== B) SGD on Open Pool only ===")
svc_b = SGDClassifier(
    loss="modified_huber", alpha=1e-4, max_iter=8, tol=1e-3, random_state=42, n_jobs=-1
)
svc_b.fit(X_pool, pool_labels)
p_b = svc_b.predict_proba(X_va)
print(f"Balanced Acc: {balanced_accuracy_score(y_val, p_b.argmax(axis=1)):.4f}")

print("\n=== C) SGD on official train + Open Pool ===")
X_all = vstack([X_tr_official, X_pool]).tocsr()
y_all = np.concatenate([y_train, pool_labels])
svc_c = SGDClassifier(
    loss="modified_huber", alpha=1e-4, max_iter=8, tol=1e-3, random_state=42, n_jobs=-1
)
svc_c.fit(X_all, y_all)
p_c = svc_c.predict_proba(X_va)
print(f"Balanced Acc: {balanced_accuracy_score(y_val, p_c.argmax(axis=1)):.4f}")

print("\n=== D) Blend official + pool ===")
for w in [0.2, 0.3, 0.4, 0.5]:
    p_blend = (1 - w) * p_a + w * p_b
    acc = balanced_accuracy_score(y_val, p_blend.argmax(axis=1))
    print(f"  Blend official + {int(w * 100)}% pool: {acc:.4f}")

print("\nExperiment 12 complete.")
