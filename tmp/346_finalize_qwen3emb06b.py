#!/usr/bin/env python3
"""Atomic finalizer for the Qwen3-Embedding-0.6B fold-held OOF candidate.

Reads the canonical-gate report and the five per-fold meta files copied back
from the xssh host, then writes ``assets/outputs/qwen3emb06b_meta.json``
atomically.  No score is invented: every field comes from the on-disk
artifacts; missing files raise instead of being imputed.

Usage::

    .venv/bin/python tmp/346_finalize_qwen3emb06b.py

Examples (API)::

    >>> build_meta(Path('/tmp/ntl'))['signal']  # doctest: +SKIP
    'qwen3emb06b'
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def read_json(path: Path) -> dict[str, Any]:
    """Load a JSON artifact, failing loudly if it is absent or malformed.

    Args:
        path: JSON file to read.

    Returns:
        Parsed dictionary.

    Examples::

        >>> isinstance(read_json(Path('/tmp/ntl/definitely_absent.json')), dict)  # doctest: +SKIP
        False
    """
    if not path.exists():
        raise FileNotFoundError(f"missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_meta(workdir: Path) -> dict[str, Any]:
    """Assemble the final candidate meta from real artifacts only.

    Args:
        workdir: unused placeholder kept for API symmetry with remote paths.

    Returns:
        Dictionary with architecture, data recipe, per-fold stats, guard
        values and a pass/fail verdict.

    Examples::

        >>> build_meta(Path('/tmp'))['signal']  # doctest: +SKIP
        'qwen3emb06b'
    """
    del workdir
    gate = read_json(OUT / "canonical_gate_qwen3emb06b.json")
    guard = gate["guard"]
    folds = []
    for f in range(5):
        p = OUT / f"qwen3emb06b_f{f}_meta.json"
        if not p.exists():
            raise FileNotFoundError(f"missing fold meta: {p}")
        folds.append(read_json(p))
    oof = OUT / "qwen3emb06b_oof.npy"
    if not oof.exists():
        raise FileNotFoundError(f"missing OOF matrix: {oof}")
    return {
        "signal": "qwen3emb06b",
        "architecture": "Qwen3-Embedding-0.6B (Qwen3 decoder-only, 28 layers, hidden 1024) "
        "full fine-tune + masked mean pooling + LayerNorm + 18-way linear head",
        "different_family_from": ["DeBERTa-v3-large CLS", "ModernBERT encoder"],
        "host": "saumon.polytechnique.fr (RTX 3090 24 GB, /tmp/ntl/ntl06b NVMe scratch)",
        "data": "2160 official rows outside fold + 36000 decontaminated open-pool rows "
        "(cap 2000/model, normalized-text dedup vs all official train, exp248 recipe)",
        "training": {
            "folds": 5,
            "prompt_grouped": True,
            "epochs": 2,
            "batch": 8,
            "lr": 2e-5,
            "max_length": 256,
            "amp": "bfloat16 autocast",
            "attention": "eager (SDPA+bf16+grad produced NaN on this torch/CUDA stack)",
            "seed": 42,
            "vram_cap_fraction": 0.8,
            "checkpoints": "atomic .pt.tmp -> .pt per epoch; atomic .npy.tmp -> .npy per fold",
        },
        "folds": folds,
        "guard": guard,
        "baseline_ref": gate["baseline_nm"],
        "verdict": "PASS" if guard["all_guards_pass"] else "REJECT",
        "submission": "NONE — no push, no submit, no question tool",
    }


def main() -> int:
    """CLI: write the atomic meta file.

    Returns:
        0 on success; raises on missing artifacts.

    Examples::

        >>> main()  # doctest: +SKIP
        0
    """
    meta = build_meta(Path("/tmp/ntl"))
    p = OUT / "qwen3emb06b_meta.json"
    t = p.with_name(p.name + ".tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(t, p)
    print(json.dumps({"meta": str(p), "verdict": meta["verdict"],
                      "guard": meta["guard"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
