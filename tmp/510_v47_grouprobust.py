#!/usr/bin/env python3
"""Pre-declared inferred-group-count robustness sweep for the v47 mix.

exp504 tested n_groups 100/150; this extends to 200/250 at k=1/2/3 on fresh
seeds. Confirms the deployed gain does not depend on guessing the exact prompt
count — important because the hidden test has no prompt_id.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/510_v47_grouprobust.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
N_GROUPS = (100, 150, 200, 250)
K_VALUES = (1, 2, 3)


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
    """Run the group-count robustness sweep.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m257 = load_mod("m257_510", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    preds = {"base": zbase.argmax(1), "v47": (zbase + 0.02671 * fam + 0.07963 * glm).argmax(1)}
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y = ctx["y"]
    report: dict[str, Any] = {}
    for ng in N_GROUPS:
        groups = m257.infer_groups(texts, ng)
        report[f"g{ng}"] = {}
        for k in K_VALUES:
            vals = {name: float(np.mean([balanced_accuracy_score(y[sample_k(groups, s, k)],
                                                                  p[sample_k(groups, s, k)])
                                         for s in range(8000, 8024)])) for name, p in preds.items()}
            report[f"g{ng}"][f"k{k}"] = {**vals, "gain": vals["v47"] - vals["base"]}
            print(f"g{ng} k{k}: base={vals['base']:.6f} v47={vals['v47']:.6f} "
                  f"gain={vals['v47'] - vals['base']:+.6f}", flush=True)
    p = OUT / "v47_grouprobust_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
