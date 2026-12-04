#!/usr/bin/env python3
"""Pre-declared k=2/3 class-distinct decoder with INFERRED groups on v47.

exp505 showed class-distinct assignment helps at k=2/3 with ORACLE prompt
groups. The hidden test has no prompt_id. This combines both real constraints:
label-free TF-IDF inferred groups (tmp/257) + class-distinct assignment, on
the deployed v47 mix. This is the closest proxy to hidden-test deployment.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/509_v47_assign_inferred.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m257', '257_pb115_inferred_groups.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample_k(groups: list[np.ndarray], seed: int, k: int) -> np.ndarray:
    """Sample min(k,len) rows per group.

    Args:
        groups: list of row-index arrays.
        seed: RNG seed.
        k: passages per group.

    Returns:
        Concatenated row indices.

    Examples::

        >>> sample_k([np.array([0, 1])], 0, 1).shape  # doctest: +SKIP
        (1,)
    """
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(g, size=min(k, len(g)), replace=False) for g in groups])


def main() -> None:
    """Score inferred-group class-distinct decoding on v47.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m257 = load_mod("m257_509", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y = ctx["y"]
    report: dict[str, Any] = {}
    for ng in (100, 150):
        groups = m257.infer_groups(texts, ng)
        for k in (2, 3):
            ac, asg = [], []
            for s in range(8000, 8032):
                rows = sample_k(groups, s, k)
                pred = Z[rows].argmax(1).copy()
                for g in groups:
                    sub = np.array([int(np.where(rows == r)[0][0]) for r in g if r in rows])
                    if not (2 <= len(sub) <= 18):
                        continue
                    ri, ci = linear_sum_assignment(-Z[rows[sub]])
                    pred[sub[ri]] = ci
                ac.append(balanced_accuracy_score(y[rows], Z[rows].argmax(1)))
                asg.append(balanced_accuracy_score(y[rows], pred))
            key = f"g{ng}_k{k}"
            report[key] = {"argmax": float(np.mean(ac)), "assign": float(np.mean(asg))}
            print(f"{key}: argmax={np.mean(ac):.6f} assign={np.mean(asg):.6f} "
                  f"delta={np.mean(asg) - np.mean(ac):+.6f}", flush=True)
    p = OUT / "v47_assign_inferred_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
