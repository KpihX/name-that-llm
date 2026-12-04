#!/usr/bin/env python3
"""15_ensemble_matched_clean.py - Blend pre-fit SVC bank + pool SGD on the clean matched-clean set."""

import warnings

warnings.filterwarnings("ignore")

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

data_dir = Path("assets/inputs/name-that-llm")
pool_dir = Path("assets/inputs/open_pool")
bank_path = Path("assets/inputs/svc_bank/prefit_198k_svc_bundle.joblib")
matched_path = Path("assets/inputs/matched_clean/nlm_matched_clean.parquet")

official = pd.read_csv(data_dir / "train.csv")
pool = pd.read_parquet(pool_dir / "ntl_open_pool.parquet")
pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
if len(pool) > 50000:
    pool = pool.groupby("model", group_keys=False).sample(frac=50000 / len(pool), random_state=42)
matched = pd.read_parquet(matched_path)

le = LabelEncoder()
y_official = le.fit_transform(official["model"])
y_pool = le.transform(pool["model"])
y_matched = le.transform(matched["model"])
labels = le.classes_
print(f"official {len(official)} | pool {len(pool)} | matched {len(matched)} | K={len(labels)}")

# ---- Pool SGD ----
char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000, sublinear_tf=True
)
word_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
)

X_off_char = char_vec.fit_transform(official["text"])
X_off_word = word_vec.fit_transform(official["text"])
X_pool_char = char_vec.transform(pool["text"])
X_pool_word = word_vec.transform(pool["text"])
X_mat_char = char_vec.transform(matched["text"])
X_mat_word = word_vec.transform(matched["text"])

X_off = hstack([X_off_char, X_off_word]).tocsr()
X_pool = hstack([X_pool_char, X_pool_word]).tocsr()
X_mat = hstack([X_mat_char, X_mat_word]).tocsr()
X_train = vstack([X_off, X_pool]).tocsr()
y_train = np.concatenate([y_official, y_pool])

sgd = SGDClassifier(
    loss="modified_huber", alpha=1e-4, max_iter=8, tol=1e-3, random_state=42, n_jobs=-1
)
sgd.fit(X_train, y_train)
p_sgd = sgd.predict_proba(X_mat)
acc_sgd = balanced_accuracy_score(y_matched, p_sgd.argmax(axis=1))
print(f"[Pool SGD] matched-clean Balanced Acc: {acc_sgd:.4f}")

# ---- Pre-fit SVC bank ----
bundle = joblib.load(bank_path)
FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could will "
    "would shall should may might must not no nor all any some each every both either neither "
    "other another such only also just very too more most less least here there when where "
    "why how what whether then now still yet even much many few little".split()
)


def shape_view(text):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_view(text):
    return " ".join(
        t.lower() if t.lower() in FUNCTION_WORDS or not t.isalnum() else "CONTENT"
        for t in re.findall(r"\w+|[^\w\s]", text)
    )


def prepare(texts, name):
    if name == "shape":
        return [shape_view(t) for t in texts]
    if name == "function":
        return [function_view(t) for t in texts]
    return list(texts)


parts = []
for name, vec, weight in bundle["views"]:
    parts.append(vec.transform(prepare(matched["text"].tolist(), name)) * weight)
X_bank = hstack(parts).tocsr()
scores = X_bank @ bundle["coef"].T + bundle["intercept"][None, :]
p_bank = np.exp(scores - scores.max(axis=1, keepdims=True))
p_bank /= p_bank.sum(axis=1, keepdims=True)
acc_bank = balanced_accuracy_score(y_matched, p_bank.argmax(axis=1))
print(
    f"[Pre-fit SVC bank] matched-clean Balanced Acc: {acc_bank:.4f} (bundle oof_ba={bundle['oof_ba']:.4f})"
)

# ---- Blend ----
print("\n=== Blend ===")
best = (0.0, None)
for w in np.linspace(0, 1, 11):
    p = (1 - w) * p_sgd + w * p_bank
    acc = balanced_accuracy_score(y_matched, p.argmax(axis=1))
    print(f"  sgd {1 - w:.1f} + bank {w:.1f}: {acc:.4f}")
    if acc > best[0]:
        best = (acc, w)
print(f"\nBEST blend: {best[0]:.4f} with bank weight {best[1]:.1f}")

print("\nExperiment 15 complete.")
