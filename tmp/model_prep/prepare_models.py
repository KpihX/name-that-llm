#!/usr/bin/env python3
"""Prepare models for Kaggle dataset - save as complete SentenceTransformer models"""

from pathlib import Path

from sentence_transformers import SentenceTransformer

output_dir = Path(
    "~/Labs/Pro/Kaggle/name-that-llm/assets/inputs/embedding_models_clean"
).expanduser()
output_dir.mkdir(parents=True, exist_ok=True)

models = [
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "intfloat/e5-base-v2",
]

for model_name in models:
    print(f"Loading {model_name}...")
    model = SentenceTransformer(model_name, device="cpu")

    # Save as a complete model (no symlinks)
    safe_name = model_name.replace("/", "--")
    save_path = output_dir / safe_name
    print(f"Saving to {save_path}...")
    model.save(str(save_path))
    print(f"  Saved successfully")

print("\nAll models prepared!")
print(f"Models saved to: {output_dir}")
print("Contents:")
for d in output_dir.iterdir():
    print(f"  {d.name}:")
    for f in d.rglob("*"):
        if f.is_file():
            print(f"    {f.relative_to(d)} ({f.stat().st_size} bytes)")
