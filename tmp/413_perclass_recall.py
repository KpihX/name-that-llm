#!/usr/bin/env python3
"""Per-class OOF recall + novel-class-skew report for the 413 experiment.

PURPOSE
-------
The novel pool is heavily skewed: rare classes (qwen3.8-max 346,
gemini-3.6-flash 784, kimi-k3 772, gpt-5.5 951, glm-5.3 2308) have far fewer
training passages than the Claude / gpt-5.6 families (~8-10k). With the
pre-declared cap of 2000/class, rare classes therefore remain under-trained and
their per-class OOF recall is noisy. This script reports the full 18-way recall
table from the assembled (2699,18) leak-free OOF, alongside the aggregate
argmax accuracy and the novel-source class counts, so the skew is auditable.

USAGE::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/413_perclass_recall.py \
        --signal assets/outputs/novelpool_qwen3emb_oof.npy

EXAMPLES (API)::

    >>> CLASSES[0], len(CLASSES)
    ('claude-fable-5', 18)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]


def atomic_write_json(path: Path, obj: dict[str, Any]) -> Path:
    """Write a JSON object atomically via a sibling ``.tmp`` file.

    Args:
        path: final destination.
        obj: JSON-serializable dictionary.

    Returns:
        The final path after replace.

    Examples::

        >>> atomic_write_json(Path('/tmp/x.json'), {'a': 1}).name  # doctest: +SKIP
        'x.json'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def per_class_report(signal: Path, build_meta: Path | None = None) -> dict[str, Any]:
    """Compute 18-way OOF recall, macro BA and the training-class-skew table.

    Args:
        signal: (2699,18) fold-held logit matrix in CLASSES column order.
        build_meta: optional ``novelpool_build_meta.json`` providing the
            ``novel_by_class`` source counts.

    Returns:
        Dictionary with aggregate accuracy, per-class recall/counts, and the
        rare-class caveat summary (classes below the 2000-row cap).

    Examples::

        >>> r = per_class_report(Path('/tmp/x.npy'))  # doctest: +SKIP
        >>> 'per_class' in r  # doctest: +SKIP
        True
    """
    logits = np.load(signal)
    if logits.shape != (2699, 18) or not np.isfinite(logits).all():
        raise RuntimeError(f"bad signal {signal}: {logits.shape}")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    pred = logits.argmax(1)
    rows: dict[str, dict[str, Any]] = {}
    for c, name in enumerate(CLASSES):
        mask = y == c
        n = int(mask.sum())
        correct = int((pred[mask] == c).sum())
        rows[name] = {
            "n_test": n,
            "correct": correct,
            "recall": round(correct / n, 6),
        }
    source_counts: dict[str, int] = {}
    if build_meta is not None and build_meta.exists():
        raw = json.loads(build_meta.read_text())
        source_counts = {str(k): int(v) for k, v in raw.get("novel_by_class", {}).items()}
    capped = {c: min(n, 2000) for c, n in source_counts.items()}
    rare = sorted([c for c, n in source_counts.items() if n < 2000], key=lambda c: source_counts[c])
    report = {
        "signal": str(signal),
        "rows": int(len(y)),
        "aggregate_argmax_accuracy": round(float((pred == y).mean()), 6),
        "macro_ba": round(float(np.mean([v["recall"] for v in rows.values()])), 6),
        "per_class": rows,
        "novel_source_counts": source_counts,
        "novel_counts_after_cap_2000": capped,
        "undertrained_classes_below_cap": rare,
        "skew_caveat": (
            "Novel passages are class-skewed; rare classes have far fewer training rows "
            "than the cap, so their per-class OOF recall is high-variance. "
            "Aggregate and macro numbers must be read with this table."
        ),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI: write the atomic per-class recall report and print the table.

    Args:
        argv: optional argument list; requires ``--signal``.

    Returns:
        0 on success.

    Examples::

        >>> main(['--signal', 'assets/outputs/x.npy'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signal", type=Path, required=True)
    ap.add_argument("--build-meta", type=Path, default=ROOT / "assets/outputs/novelpool_build_meta.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    report = per_class_report(args.signal, args.build_meta)
    out = args.out or ROOT / "assets/outputs/novelpool_qwen3emb_perclass_recall.json"
    atomic_write_json(out, report)
    print(f"aggregate={report['aggregate_argmax_accuracy']:.6f} macro_BA={report['macro_ba']:.6f}")
    for name, r in report["per_class"].items():
        src = report["novel_source_counts"].get(name, -1)
        print(f"{name:26s} recall={r['recall']:.4f} n={r['n_test']:3d} novel_rows={src:5d}")
    print(f"undertrained(<2000)={report['undertrained_classes_below_cap']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
