#!/usr/bin/env python3
"""Decode small OOF artifacts mined from lightningv08/ntl-olmo2-native24-final-inference-assets.

All candidates are already downloaded (light Kaggle CLI calls) into tmp/dl_olmo2_native24/.
Every decoded matrix is written atomically to assets/outputs/<name>_oof.npy in canonical
CLASSES column order and train-row order. No model weights / heavy inference is involved.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

DL = ROOT / "tmp" / "dl_olmo2_native24"
OUT = ROOT / "assets" / "outputs"

# name -> (npz path relative to DL, key, slice index or None, id-key or None, source note)
CANDIDATES: dict[str, tuple[str, str, int | None, str | None, str]] = {
    "q8native24_plain": (
        "ntl-native-q8-multidepth-fivefold-0679/oof_reference.npz",
        "plain",
        None,
        None,
        "Qwen3-Embedding-8B native24 multidepth, 5 outer folds, fold-held adapters; manifest original_splits_sha256 pinned",
    ),
    "q8native24_center": (
        "ntl-native-q8-multidepth-fivefold-0679/oof_reference.npz",
        "centered",
        None,
        None,
        "same backbone, centered readout; calibration from frozen inner-only Stage27 parameters",
    ),
    "wemm4_plain": (
        "ntl-native-wemm4-fivefold-0679/oof_reference.npz",
        "plain",
        None,
        None,
        "WeMM-Embedding-4B expanded multidepth, 5 outer folds, full_official_fits=0; id-less, assumed train row order",
    ),
    "wemm4_center": (
        "ntl-native-wemm4-fivefold-0679/oof_reference.npz",
        "centered",
        None,
        None,
        "same backbone, centered readout (CE + 0.5 centeredCE); id-less, assumed train row order",
    ),
    "tailstress_plain": (
        "notebook-inputs/notebook-inputs/ntl-remote-tail-oof/large_context_stress_oof.npz",
        "plain",
        None,
        "ids",
        "Qwen14 joint centered head C=.0005, 5 controlled outer folds; ids aligned to train",
    ),
    "lora24_center2": (
        "notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz",
        "center",
        2,
        "ids",
        "lora24 5-fold center slice 2 (near-duplicate diagnostic vs existing C24; corr ~0.877)",
    ),
}


def atomic_save(name: str, arr: np.ndarray) -> Path:
    p = OUT / f"{name}_oof.npy"
    t = p.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, arr)
    t.replace(p)
    return p


def decode(name: str, spec: tuple[str, str, int | None, str | None, str]) -> dict:
    rel, key, sl, idkey, note = spec
    z = np.load(DL / rel, allow_pickle=True)
    a = np.asarray(z[key], dtype=float)
    if sl is not None:
        a = a[sl]
    if a.ndim == 3:
        a = a.mean(0)
    labels = list(z["labels"]) if "labels" in z.files else None
    if labels is not None:
        a = a[:, [labels.index(c) for c in cg.CLASSES]]
    elif a.shape[1] != len(cg.CLASSES):
        raise ValueError(f"{name}: no label map and width {a.shape[1]}")
    if idkey is not None:
        ids = z[idkey].tolist()
        rows = np.array([cg.context()["id2row"][i] for i in ids])
        full = np.full((cg.context()["N"], len(cg.CLASSES)), np.nan)
        full[rows] = a
        if not np.isfinite(full).all():
            raise ValueError(f"{name}: incomplete train coverage ({len(ids)} rows)")
        a = full
    if a.shape != (cg.context()["N"], len(cg.CLASSES)) or not np.isfinite(a).all():
        raise ValueError(f"{name}: bad decoded matrix {a.shape}")
    p = atomic_save(name, a)
    ctx = cg.context()
    y, m0 = ctx["y"], ctx["m0"]
    return {
        "signal": name,
        "source_file": rel,
        "source_key": key,
        "slice": sl,
        "id_alignment": idkey or "assumed train row order (id-less artifact)",
        "provenance_note": note,
        "decoded_shape": list(a.shape),
        "saved_to": str(p.relative_to(ROOT)),
        "argmax_ba_full": round(float((a.argmax(1) == y).mean()), 6),
        "argmax_acc_outer0": round(float((a[m0].argmax(1) == y[m0]).mean()), 6),
        "value_range": [round(float(a.min()), 6), round(float(a.max()), 6)],
    }


def main() -> None:
    ctx = cg.context()  # fail early if assets are missing
    meta = {
        "task": "mine small OOF/readout artifacts from lightningv08/ntl-olmo2-native24-final-inference-assets",
        "note": "OLMo2-native24 component itself is final_not_OOF / synthetic-features-only; "
        "signals below come from other small components of the same collection.",
        "open_pool_check": "crtproduction/name-that-llm-open-pool (245k rows, 2026-11-30): only raw pool "
        "parquet + summary CSVs/figures/logs; no OOF/prediction/readout file.",
        "decoded": [decode(n, s) for n, s in CANDIDATES.items()],
        "not_decoded": [
            {
                "file": "name-that-llm-artifacts/ntl-olmo2-native24-final-inference-assets/readouts.npz",
                "shape": {
                    "plain_coef": [18, 24576],
                    "center_coef": [18, 24576],
                    "plain_intercept": [18],
                    "center_intercept": [18],
                    "classes": [18],
                },
                "reason": "readout weights only; requires OLMo-2-7B retained-layer features "
                "(not shipped: synthetic_anchors.npz only, final_not_OOF=true).",
            },
            {
                "file": "notebook-inputs/notebook-inputs/ntl-remote-tail-oof/large_context_stress_oof.npz:predictions",
                "shape": [2, 3, 3, 2699, 18],
                "reason": "5-D scenario/method tensor, not a single (2699,18) matrix; documented, not force-fit.",
            },
            {
                "file": "name-that-llm-artifacts/ntl-oof-validation-cache/diverse_oof.npz (45.4 MB), "
                "finetuned_oof.npz (35.4 MB)",
                "reason": "excluded by <=20 MB file-size rule.",
            },
        ],
    }
    p = OUT / "olmo2_native24_decode_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    t.replace(p)
    print(json.dumps(meta, indent=2))
    print(f"decoded {len(meta['decoded'])} signals -> {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
