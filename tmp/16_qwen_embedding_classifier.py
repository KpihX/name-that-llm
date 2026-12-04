#!/usr/bin/env python3
"""16_qwen_embedding_classifier.py - Qwen3-Embedding features + classifier on clean matched-clean."""

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

data_dir = Path("assets/inputs/name-that-llm")
pool_dir = Path("assets/inputs/open_pool")
matched_path = Path("assets/inputs/matched_clean/nlm_matched_clean.parquet")
out_dir = Path("assets/outputs")
out_dir.mkdir(exist_ok=True)

device = (
    "xpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print(f"device: {device}")

MODEL_NAME = "assets/models/qwen3-embedding-0.6b"
INSTRUCTION = "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: "

official = pd.read_csv(data_dir / "train.csv")
pool = pd.read_parquet(pool_dir / "ntl_open_pool.parquet")
pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
if len(pool) > 30000:
    pool = pool.groupby("model", group_keys=False).sample(frac=30000 / len(pool), random_state=42)
matched = pd.read_parquet(matched_path)

le = LabelEncoder()
y_official = le.fit_transform(official["model"])
y_pool = le.transform(pool["model"])
y_matched = le.transform(matched["model"])
labels = le.classes_
print(f"official {len(official)} | pool {len(pool)} | matched {len(matched)} | K={len(labels)}")

cache = out_dir / "qwen_embeds_matched.npz"
if cache.exists():
    z = np.load(cache)
    E_official, E_pool, E_matched = z["E_official"], z["E_pool"], z["E_matched"]
    print("loaded cached embeddings")
else:
    print(f"loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    def encode(texts, bs=8):
        embs = []
        for i in tqdm(range(0, len(texts), bs), desc="embed"):
            batch = [INSTRUCTION + t for t in texts[i : i + bs]]
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                out = model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(emb.float().cpu().numpy())
        return np.vstack(embs)

    E_official = encode(official["text"].tolist())
    E_pool = encode(pool["text"].tolist())
    E_matched = encode(matched["text"].tolist())
    np.savez_compressed(cache, E_official=E_official, E_pool=E_pool, E_matched=E_matched)
    print("saved embeddings")

scaler = StandardScaler()
X_off = scaler.fit_transform(E_official)
X_pool = scaler.transform(E_pool)
X_mat = scaler.transform(E_matched)
X_train = np.vstack([X_off, X_pool])
y_train = np.concatenate([y_official, y_pool])

clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
clf.fit(X_train, y_train)
p_lr = clf.predict_proba(X_mat)
acc_lr = balanced_accuracy_score(y_matched, p_lr.argmax(axis=1))
print(f"[Qwen Embedding + LR] matched-clean Balanced Acc: {acc_lr:.4f}")

clf2 = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
)
clf2.fit(X_train, y_train)
p_hgb = clf2.predict_proba(X_mat)
acc_hgb = balanced_accuracy_score(y_matched, p_hgb.argmax(axis=1))
print(f"[Qwen Embedding + HGB] matched-clean Balanced Acc: {acc_hgb:.4f}")

np.save(out_dir / "probs_qwen_lr.npy", p_lr)
np.save(out_dir / "probs_qwen_hgb.npy", p_hgb)
print("\nExperiment 16 complete.")
