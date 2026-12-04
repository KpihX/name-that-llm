#!/usr/bin/env python3
"""Pre-declared int8 quantization of the 454 compact head for notebook deployment.

454 showed a capped 8k-feature head retains ~91% of the unseen-prompt proxy gain
but its full-precision coef matrix (18x8000 float64 = 3 MB) exceeds the 200 KB
notebook budget. This test applies deterministic per-row int8 quantization to
the coef matrix and idf arrays, measures the resulting envelope size, and checks
coefficient reproduction error against the full-precision envelope. No eval tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/455_quantize_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
CAPS = (4000, 8000)


def atomic(obj: dict[str, Any]) -> None:
    """Persist the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "quantize_head_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def quantize(arr: np.ndarray) -> dict[str, Any]:
    """Per-row int8 quantization with a float32 scale per row.

    Args:
        arr: 2-D float array of shape (rows, cols).

    Returns:
        Dict with ``q`` (int8 as nested lists) and ``scale`` per row.

    Examples::

        >>> d = quantize(np.array([[1.0, -2.0], [0.5, 0.25]]))
        >>> len(d['q']) == 2 and len(d['scale']) == 2
        True
    """
    scale = np.abs(arr).max(axis=1) / 127.0
    scale = np.maximum(scale, 1e-12)
    q = np.clip(np.round(arr / scale[:, None]), -127, 127).astype(np.int8)
    return {"q": q.tolist(), "scale": scale.tolist()}


def dequantize(q: list[list[int]], scale: list[float]) -> np.ndarray:
    """Inverse of ``quantize``.

    Args:
        q: nested int lists.
        scale: per-row scale factors.

    Returns:
        Dequantized float array.

    Examples::

        >>> dequantize([[1, -2]], [0.01]).shape
        (1, 2)
    """
    return np.asarray(q, dtype=float) * np.asarray(scale, dtype=float)[:, None]


def main() -> None:
    """Quantize each cap and report size + coefficient fidelity.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    report: dict[str, Any] = {"budget_bytes": 200_000, "cells": {}}
    env = json.loads((OUT / "454_envelope.json").read_text())
    for cap in CAPS:
        wc = int(round(cap * 0.4))
        cc = cap - wc
        word_tokens = env["word"]["tokens"][:wc]
        word_idf = np.asarray(env["word"]["idf"])[:wc]
        char_tokens = env["char"]["tokens"][:cc]
        char_idf = np.asarray(env["char"]["idf"])[:cc]
        coef = np.asarray(env["coef"], dtype=float)[:, :cap]
        inter = np.asarray(env["intercept"], dtype=float)
        qc = quantize(coef)
        qi = quantize(inter.reshape(-1, 1))
        compact = {
            "version": 2,
            "classes": env["classes"],
            "word": {"tokens": word_tokens, "idf_q": quantize(word_idf.reshape(1, -1))},
            "char": {"tokens": char_tokens, "idf_q": quantize(char_idf.reshape(1, -1))},
            "coef_q": qc,
            "intercept_q": qi,
            "params": env["params"],
        }
        blob = json.dumps(compact, separators=(",", ":"))
        dq = dequantize(qc["q"], qc["scale"])
        max_err = float(np.abs(dq - coef).max())
        report["cells"][str(cap)] = {
            "bytes": len(blob),
            "within_budget": len(blob) <= 200_000,
            "coef_max_abs_err": max_err,
            "coef_relative_err": max_err / max(float(np.abs(coef).max()), 1e-12),
        }
        print(f"cap={cap} bytes={len(blob)} within={len(blob) <= 200_000} coef_err={max_err:.6f}", flush=True)
        path = OUT / f"455_envelope_int8_cap{cap}.json"
        path.write_text(blob)
    atomic(report)


if __name__ == "__main__":
    main()
