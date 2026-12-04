#!/usr/bin/env python3
"""04_advanced_ensemble - advanced ensemble with stacking, calibration, more models"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lab.kit import Context
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

Context.display()

# Device detection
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

# ============================================================
# 1. MORE EMBEDDING MODELS (5 total)
# ============================================================
embedding_models = [
    "BAAI/bge-small-en-v1.5",  # 384
    "BAAI/bge-base-en-v1.5",  # 768
    "BAAI/bge-large-en-v1.5",  # 1024
    "intfloat/e5-small-v2",  # 384
    "intfloat/e5-base-v2",  # 768
]

all_train_embeds = []
all_test_embeds = []

for model_name in embedding_models:
    print(f"\n=== Loading {model_name} ===")
    model = SentenceTransformer(model_name, device=device)

    print(f"Extracting train embeddings...")
    train_embeds = model.encode(
        train["text"].tolist(), batch_size=32, show_progress_bar=True, convert_to_numpy=True
    )
    all_train_embeds.append(train_embeds)
    print(f"  Shape: {train_embeds.shape}")

    print(f"Extracting test embeddings...")
    test_embeds = model.encode(
        test["text"].tolist(), batch_size=32, show_progress_bar=True, convert_to_numpy=True
    )
    all_test_embeds.append(test_embeds)
    print(f"  Shape: {test_embeds.shape}")

X_train_embeds = np.hstack(all_train_embeds)
X_test_embeds = np.hstack(all_test_embeds)
print(f"\n=== Combined embeddings shape: {X_train_embeds.shape} ===")


# ============================================================
# 2. RICHER STYLOMETRIC FEATURES
# ============================================================
def extract_stylometric(texts):
    feats = []
    for text in tqdm(texts, desc="Stylometric"):
        words = text.split()
        chars = list(text)
        n_words = len(words)
        n_chars = len(chars)

        if n_words == 0:
            feats.append([0] * 60)
            continue

        word_lens = [len(w) for w in words]
        avg_word_len = np.mean(word_lens)
        std_word_len = np.std(word_lens)
        min_word_len = np.min(word_lens)
        max_word_len = np.max(word_lens)

        # Char frequencies
        char_freq = {}
        for c in chars:
            char_freq[c] = char_freq.get(c, 0) + 1

        punc = sum(1 for c in chars if c in ".,;:!?")
        punc_ratio = punc / max(n_chars, 1)

        caps = sum(1 for c in chars if c.isupper())
        caps_ratio = caps / max(n_chars, 1)

        digits = sum(1 for c in chars if c.isdigit())
        digit_ratio = digits / max(n_chars, 1)

        # Special tokens
        code_blocks = text.count("```")
        inline_code = text.count("`") - 3 * code_blocks
        latex_math = text.count("$")
        bullet_points = text.count("\n- ") + text.count("\n* ")
        numbered_list = sum(
            1
            for line in text.split("\n")
            if line.strip() and line.strip()[0].isdigit() and ". " in line[:5]
        )

        # Sentence structure
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        n_sentences = len(sentences)
        avg_sent_len = n_words / max(n_sentences, 1)
        sent_lens = [len(s.split()) for s in sentences]
        std_sent_len = np.std(sent_lens) if sent_lens else 0

        # Vocabulary
        unique_words = len(set(w.lower() for w in words))
        ttr = unique_words / max(n_words, 1)

        # Function words
        function_words = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "as",
            "is",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "can",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "their",
            "them",
            "they",
            "he",
            "she",
            "his",
            "her",
            "we",
            "us",
            "our",
            "you",
            "your",
            "i",
            "me",
            "my",
            "mine",
        }
        func_count = sum(1 for w in words if w.lower() in function_words)
        func_ratio = func_count / max(n_words, 1)

        # Common LLM markers
        hedging = sum(
            1
            for w in words
            if w.lower()
            in {
                "perhaps",
                "maybe",
                "possibly",
                "likely",
                "probably",
                "seems",
                "appears",
                "suggests",
                "indicates",
                "might",
                "could",
            }
        )
        hedging_ratio = hedging / max(n_words, 1)

        transition_words = sum(
            1
            for w in words
            if w.lower()
            in {
                "however",
                "therefore",
                "moreover",
                "furthermore",
                "additionally",
                "consequently",
                "thus",
                "hence",
                "accordingly",
                "nevertheless",
                "nonetheless",
                "meanwhile",
                "subsequently",
            }
        )
        transition_ratio = transition_words / max(n_words, 1)

        # Paragraph structure
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        n_paragraphs = len(paragraphs)

        feat = [
            n_words,
            n_chars,
            avg_word_len,
            std_word_len,
            min_word_len,
            max_word_len,
            punc_ratio,
            caps_ratio,
            digit_ratio,
            code_blocks,
            inline_code,
            latex_math,
            bullet_points,
            numbered_list,
            n_sentences,
            avg_sent_len,
            std_sent_len,
            n_paragraphs,
            ttr,
            func_ratio,
            hedging_ratio,
            transition_ratio,
        ]
        feat += [0] * (60 - len(feat))
        feats.append(feat[:60])
    return np.array(feats)


print("\n=== Extracting stylometric features ===")
train_stylo = extract_stylometric(train["text"].tolist())
test_stylo = extract_stylometric(test["text"].tolist())
print(f"Train stylometric: {train_stylo.shape}")
print(f"Test stylometric: {test_stylo.shape}")

scaler = StandardScaler()
train_stylo_scaled = scaler.fit_transform(train_stylo)
test_stylo_scaled = scaler.transform(test_stylo)

# ============================================================
# 3. COMBINE ALL FEATURES
# ============================================================
X_train = np.hstack([X_train_embeds, train_stylo_scaled])
X_test = np.hstack([X_test_embeds, test_stylo_scaled])
print(f"\n=== Final feature shapes: {X_train.shape}, {X_test.shape} ===")

le = LabelEncoder()
y = le.fit_transform(train["model"])
print(f"Classes: {le.classes_}")

# ============================================================
# 4. ADVANCED ENSEMBLE
# ============================================================
print("\n=== Building advanced ensemble ===")

# Base classifiers with different configs
base_clfs = [
    ("lr1", LogisticRegression(max_iter=2000, C=0.3, random_state=42, solver="lbfgs")),
    ("lr2", LogisticRegression(max_iter=2000, C=1.0, random_state=42, solver="lbfgs")),
    ("lr3", LogisticRegression(max_iter=2000, C=3.0, random_state=42, solver="lbfgs")),
    (
        "hgb1",
        HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
        ),
    ),
    (
        "hgb2",
        HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.03, max_depth=8, random_state=42
        ),
    ),
    (
        "hgb3",
        HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.02, max_depth=10, random_state=42
        ),
    ),
]

# Calibrated versions for better probabilities
calibrated_clfs = []
for name, clf in base_clfs:
    calibrated = CalibratedClassifierCV(clf, cv=3, method="isotonic", ensemble=True)
    calibrated_clfs.append((f"cal_{name}", calibrated))

# Voting ensemble (soft voting with calibrated classifiers)
voting = VotingClassifier(estimators=calibrated_clfs, voting="soft")

print("Training voting ensemble on ALL data...")
voting.fit(X_train, y)

# Stacking ensemble with meta-learner
stacking = StackingClassifier(
    estimators=base_clfs[:4],  # Use first 4 as base
    final_estimator=LogisticRegression(max_iter=2000, C=1.0, random_state=42, solver="lbfgs"),
    cv=None,
    n_jobs=-1,
)
print("Training stacking ensemble on ALL data...")
stacking.fit(X_train, y)

# ============================================================
# 5. PREDICT AND WEIGHTED AVERAGE
# ============================================================
print("\n=== Predicting on test ===")
probs_voting = voting.predict_proba(X_test)
probs_stacking = stacking.predict_proba(X_test)

# Weighted average (voting gets 0.6, stacking 0.4 based on typical performance)
probs_avg = 0.6 * probs_voting + 0.4 * probs_stacking
pred_indices = probs_avg.argmax(axis=1)
pred_labels = le.inverse_transform(pred_indices)

# Create submission
submission = pd.DataFrame({"id": test["id"], "model": pred_labels})
submission.to_parquet("assets/outputs/submission_advanced.parquet", index=False)
print(f"\nSubmission saved to assets/outputs/submission_advanced.parquet")
print(submission)

# Save probabilities
np.save("assets/outputs/probs_voting.npy", probs_voting)
np.save("assets/outputs/probs_stacking.npy", probs_stacking)
np.save("assets/outputs/probs_avg.npy", probs_avg)
print("Probabilities saved.")

# Train accuracy check
train_pred_voting = voting.predict(X_train)
train_acc_voting = balanced_accuracy_score(y, train_pred_voting)
train_pred_stacking = stacking.predict(X_train)
train_acc_stacking = balanced_accuracy_score(y, train_pred_stacking)
print(
    f"\nTrain balanced accuracy - Voting: {train_acc_voting:.4f}, Stacking: {train_acc_stacking:.4f}"
)

print("\n=== Done ===")
