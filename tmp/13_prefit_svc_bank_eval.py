#!/usr/bin/env python3
"""13_prefit_svc_bank_eval.py - Apply the community pre-fit SVC bank to our prompt-grouped holdout."""

import warnings

warnings.filterwarnings("ignore")

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

data_dir = Path("assets/inputs/name-that-llm")
bundle_path = Path("assets/inputs/svc_bank/prefit_198k_svc_bundle.joblib")

train = pd.read_csv(data_dir / "train.csv")

pids = sorted(train["prompt_id"].unique())
rng = np.random.default_rng(42)
rng.shuffle(pids)
n_val = 30
val_pids = set(pids[:n_val])
train_pids = set(pids[n_val:])

tr = train[train["prompt_id"].isin(train_pids)].reset_index(drop=True)
va = train[train["prompt_id"].isin(val_pids)].reset_index(drop=True)

le = LabelEncoder()
y_val = le.fit_transform(va["model"])
labels = le.classes_
print(f"Val rows: {len(va)} | classes: {len(labels)}")

bundle = joblib.load(bundle_path)
print(f"Bundle oof_ba: {bundle['oof_ba']:.4f} | coef: {bundle['coef'].shape}")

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


texts_va = va["text"].tolist()
parts = []
for name, vec, weight in bundle["views"]:
    prepared = prepare(texts_va, name)
    X = vec.transform(prepared)
    parts.append(X * weight)
    print(f"view {name:9s} weight {weight:.1f} -> {X.shape}")

X_all = hstack(parts).tocsr()
scores = X_all @ bundle["coef"].T + bundle["intercept"][None, :]
pred_idx = scores.argmax(axis=1)
acc = balanced_accuracy_score(y_val, pred_idx)
print(f"\n[Pre-fit SVC bank] Balanced Acc on holdout: {acc:.4f}")

# Per-class recall
from sklearn.metrics import classification_report

print("\nPer-class recall:")
recalls = classification_report(y_val, pred_idx, target_names=labels, output_dict=True)
for label in labels:
    print(f"  {label:24s} {recalls[label]['recall']:.3f}")

print("\nExperiment 13 complete.")
