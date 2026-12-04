#!/usr/bin/env python3
"""00_explore_data - explore Name That LLM competition data"""

from pathlib import Path

import pandas as pd
from lab.kit import Context

Context.display()

# Load data
data_dir = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")
sample_sub = pd.read_parquet(data_dir / "sample_submission.parquet")

print("=== TRAIN ===")
print(f"Shape: {train.shape}")
print(f"Columns: {list(train.columns)}")
print(f"\nModel distribution:")
print(train["model"].value_counts())
print(f"\nPrompt distribution:")
print(train["prompt_id"].value_counts().head(20))
print(f"\nUnique prompts: {train['prompt_id'].nunique()}")
print(f"\nSample text (first 200 chars):")
print(train.iloc[0]["text"][:200])

print("\n=== TEST ===")
print(f"Shape: {test.shape}")
print(f"Columns: {list(test.columns)}")
print(f"\nSample text (first 200 chars):")
print(test.iloc[0]["text"][:200])

print("\n=== SAMPLE SUBMISSION ===")
print(f"Shape: {sample_sub.shape}")
print(f"Columns: {list(sample_sub.columns)}")
print(sample_sub.head())

# Text length stats
train["text_len"] = train["text"].str.len()
print("\n=== TEXT LENGTH STATS (train) ===")
print(train.groupby("model")["text_len"].describe())

# Prompt distribution per model
prompt_model = train.groupby(["prompt_id", "model"]).size().unstack(fill_value=0)
print(f"\n=== PROMPT-MODEL MATRIX SHAPE ===")
print(prompt_model.shape)
print(f"Prompts with all 18 models: {(prompt_model.sum(axis=1) == 18).sum()}")
print(f"Min models per prompt: {prompt_model.sum(axis=1).min()}")
print(f"Max models per prompt: {prompt_model.sum(axis=1).max()}")
