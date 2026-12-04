#!/usr/bin/env python3
"""Prepare models for Kaggle - save without Normalize module for ST v5.7.0 compatibility"""

from pathlib import Path

from sentence_transformers import SentenceTransformer

output_dir = Path(
    "~/Labs/Pro/Kaggle/name-that-llm/assets/inputs/embedding_models_clean_v2"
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

    # Remove the Normalize module (keep only Transformer + Pooling)
    # The modules are: 0_Transformer, 1_Pooling, 2_Normalize
    # We want to keep only 0_Transformer and 1_Pooling
    new_modules = []
    for module in model:
        module_name = type(module).__name__
        if module_name != "Normalize":
            new_modules.append(module)
        else:
            print(f"  Skipping Normalize module")

    # Create new model without Normalize
    from sentence_transformers import SentenceTransformer

    new_model = SentenceTransformer(modules=new_modules, device="cpu")

    # Save as a complete model
    safe_name = model_name.replace("/", "--")
    save_path = output_dir / safe_name
    print(f"Saving to {save_path}...")
    new_model.save(str(save_path))
    print(f"  Saved successfully")

print("\nAll models prepared!")
print(f"Models saved to: {output_dir}")
print("Contents:")
for d in output_dir.iterdir():
    print(f"  {d.name}:")
    for f in d.rglob("*"):
        if f.is_file():
            print(f"    {f.relative_to(d)} ({f.stat().st_size} bytes)")
