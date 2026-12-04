#!/usr/bin/env python3
"""01_baseline_embeddings - baseline with BGE-small embeddings + classifier"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lab.kit import Context
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

Context.display()

# Device detection: XPU (local Intel Arc) -> CUDA (remote NVIDIA) -> CPU
if hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Using device: {device}")

# Load data
data_dir = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")

# Use BGE-small-en-v1.5 for embeddings (fast, 134MB, good quality)
model_name = "BAAI/bge-small-en-v1.5"
print(f"Loading {model_name}...")
model = SentenceTransformer(model_name, device=device)


def get_embeddings(texts, batch_size=32):
    """Extract embeddings using sentence-transformers"""
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True
    )
    return embeddings


print("Extracting train embeddings...")
train_embeds = get_embeddings(train["text"].tolist())
print(f"Train embeddings shape: {train_embeds.shape}")

print("Extracting test embeddings...")
test_embeds = get_embeddings(test["text"].tolist())
print(f"Test embeddings shape: {test_embeds.shape}")

# Prepare labels
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(train["model"])
print(f"Classes: {le.classes_}")

# GroupKFold by prompt_id to avoid leakage
groups = train["prompt_id"].values
gkf = GroupKFold(n_splits=5)

# Baseline: Logistic Regression
print("\n=== Logistic Regression (GroupKFold) ===")
lr_scores = []
for fold, (tr_idx, val_idx) in enumerate(gkf.split(train_embeds, y, groups)):
    X_tr, X_val = train_embeds[tr_idx], train_embeds[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_val)
    score = balanced_accuracy_score(y_val, pred)
    lr_scores.append(score)
    print(f"  Fold {fold}: {score:.4f}")
print(f"  Mean: {np.mean(lr_scores):.4f} ± {np.std(lr_scores):.4f}")

# HistGradientBoosting
print("\n=== HistGradientBoosting (GroupKFold) ===")
hgb_scores = []
for fold, (tr_idx, val_idx) in enumerate(gkf.split(train_embeds, y, groups)):
    X_tr, X_val = train_embeds[tr_idx], train_embeds[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_val)
    score = balanced_accuracy_score(y_val, pred)
    hgb_scores.append(score)
    print(f"  Fold {fold}: {score:.4f}")
print(f"  Mean: {np.mean(hgb_scores):.4f} ± {np.std(hgb_scores):.4f}")

# Train final model on all data
print("\n=== Final model on all train data ===")
final_clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42)
final_clf.fit(train_embeds, y)

# Predict on test
test_pred = final_clf.predict(test_embeds)
test_pred_labels = le.inverse_transform(test_pred)

# Create submission
submission = pd.DataFrame({"id": test["id"], "model": test_pred_labels})
submission.to_parquet("assets/outputs/submission_baseline.parquet", index=False)
print(f"\nSubmission saved to assets/outputs/submission_baseline.parquet")
print(submission)

# Save embeddings for future use
np.save("assets/outputs/train_embeds_bge_small.npy", train_embeds)
np.save("assets/outputs/test_embeds_bge_small.npy", test_embeds)
np.save("assets/outputs/train_labels.npy", y)
print("Embeddings saved.")
