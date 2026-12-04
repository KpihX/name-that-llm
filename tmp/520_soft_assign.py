#!/usr/bin/env python3
"""Pre-declared soft-assignment relaxation on the v47 mix.

Hard class-distinct assignment (exp505/509) gives a small gain but needs exact
group inference. A soft Sinkhorn relaxation on the k x 18 logits within each
group is robust to group noise. Pre-declared rho grid; fresh k=2 seeds with
oracle groups.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/520_soft_assign.py  # doctest: +SKIP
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
RHOS = (0.5, 1.0, 2.0)


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Score soft-assignment variants on v47.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_520", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {}
    base_ba = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                     Z.argmax(1)[m321.sample_k(groups, s, 2)]) for s in range(8000, 8032)]))
    report["argmax"] = base_ba
    print(f"argmax fresh={base_ba:.6f}", flush=True)
    for rho in RHOS:
        pred = Z.argmax(1).copy()
        for g in groups:
            if len(g) < 2 or len(g) > 18:
                continue
            L = Z[g] / rho
            P = np.exp(L - L.max(1, keepdims=True))
            for _ in range(20):
                P /= P.sum(1, keepdims=True)
                P /= P.sum(0, keepdims=True)
            pred[g] = P.argmax(1)
        ba = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                    pred[m321.sample_k(groups, s, 2)]) for s in range(8000, 8032)]))
        report[f"rho{rho}"] = ba
        print(f"rho={rho} fresh={ba:.6f} delta={ba - base_ba:+.6f}", flush=True)
    p = OUT / "soft_assign_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
