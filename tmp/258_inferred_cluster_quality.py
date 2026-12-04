#!/usr/bin/env python3
"""Diagnostic: how well do the label-free inferred clusters recover prompt_id?

Read-only w.r.t. the evaluator: this compares the pre-declared TF-IDF/average-
linkage clusters of §47 against the *oracle* groups strictly as a post-hoc
explanation of why k=150 wins. Oracle labels are never used to build the
clusters, fit weights, or score the gate.

Usage::

    .venv/bin/python tmp/258_inferred_cluster_quality.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "eval257", ROOT / "tmp" / "257_pb115_inferred_groups.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main() -> int:
    """Append the cluster-quality diagnostic to the §47 meta atomically."""
    ctx = m.cg.context()
    truth = m.cg.context()["train"]["prompt_id"].astype(str).to_numpy()
    texts = ctx["train"]["text"].astype(str).tolist()
    meta_path = ROOT / "assets" / "outputs" / "pb115_inferred_groups_meta.json"
    report = json.loads(meta_path.read_text())
    quality: dict[str, dict[str, float]] = {}
    for k in m.K_SWEEP:
        g = m.infer_groups(texts, k)
        labels = np.empty(len(texts), dtype=int)
        for i, idx in enumerate(g):
            labels[idx] = i
        h, c, v = homogeneity_completeness_v_measure(truth, labels)
        quality[str(k)] = {
            "adjusted_rand": float(adjusted_rand_score(truth, labels)),
            "nmi": float(normalized_mutual_info_score(truth, labels)),
            "homogeneity": float(h),
            "completeness": float(c),
            "v_measure": float(v),
        }
        print(
            f"k={k}: ARI={quality[str(k)]['adjusted_rand']:.4f} hom={h:.4f} comp={c:.4f}",
            flush=True,
        )
    report["cluster_quality_vs_oracle_diagnostic_only"] = quality
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(meta_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
