#!/usr/bin/env python3
"""14_matched_clean_eval.py - Evaluate the pre-fit SVC bank on the external matched-clean set (no leakage)."""

import warnings

warnings.filterwarnings("ignore")

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

bundle_path = Path("assets/inputs/svc_bank/prefit_198k_svc_bundle.joblib")
data_path = Path("assets/inputs/matched_clean/nlm_matched_clean.parquet")

df = pd.read_parquet(data_path)
print(f"matched-clean: {len(df)} rows | columns: {df.columns.tolist()}")

le = LabelEncoder()
y = le.fit_transform(df["model"])
labels = le.classes_
print(f"classes: {len(labels)}")

bundle = joblib.load(bundle_path)
print(f"bundle oof_ba: {bundle['oof_ba']:.4f}")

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


texts = df["text"].tolist()
parts = []
for name, vec, weight in bundle["views"]:
    X = vec.transform(prepare(texts, name))
    parts.append(X * weight)

X_all = hstack(parts).tocsr()
scores = X_all @ bundle["coef"].T + bundle["intercept"][None, :]
pred_idx = scores.argmax(axis=1)
acc = balanced_accuracy_score(y, pred_idx)
print(f"\n[Pre-fit SVC bank on matched-clean] Balanced Acc: {acc:.4f}")

recalls = classification_report(y, pred_idx, target_names=labels, output_dict=True)
print("\nPer-class recall:")
for label in labels:
    print(f"  {label:24s} {recalls[label]['recall']:.3f}")

print("\nExperiment 14 complete.")
