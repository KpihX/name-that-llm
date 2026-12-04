#!/usr/bin/env python3
"""Label-free prompt-centering probe on the assembled Qwen3Emb OOF.

The Qwen3Emb logits are clean (F1 0.473) but highly correlated with the base
stack (F2 0.846) and non-additive (F3 -0.000134). The project's center trick
(subtracting a prompt-group mean from unlabeled features) previously turned a
plain readout into the strongest orthogonal signal. This script applies the
same label-free transform to the Qwen3Emb log-probs using TF-IDF text-inferred
groups (k pre-declared, no prompt_id, no labels in the centering statistic) and
re-runs the canonical F1/F2/F3 guard. No tuning on outer0, no test data.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('p', 'tmp/381_qwen_center_probe.py')  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
KS = (100, 150, 180)


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m257', 'tmp/257_pb115_inferred_groups.py')  # doctest: +SKIP
        >>> callable(m.infer_groups)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Center the OOF at each pre-declared k, gate, and persist the report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m257 = load_mod("m257_381", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    a = np.load(OUT / "qwen3emb06b_oof.npy")
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    report: dict[str, Any] = {"base_guard": cg.guarded_accept(a, "qwen3emb06b"), "variants": {}}
    for k in KS:
        groups = m257.infer_groups(texts, k)
        b = a.copy()
        for g in groups:
            if len(g) >= 2:
                b[g] -= b[g].mean(0, keepdims=True)
        guard = cg.guarded_accept(b, f"qwen_center_k{k}")
        report["variants"][f"k{k}"] = guard
        p = OUT / f"qwen3emb_center_k{k}_oof.npy"
        t = p.with_suffix(".npy.tmp")
        with t.open("wb") as fh:
            np.save(fh, b)
        t.replace(p)
        print(
            f"k={k:3d} outer0={guard['outer0']:.6f} corr={guard['corr']:.6f} "
            f"gain={guard['gain']:+.6f} pass={guard['all_guards_pass']}",
            flush=True,
        )
    dest = OUT / "qwen3emb_center_probe_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"DONE -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
