#!/usr/bin/env python3
"""Pre-declared k=1/2/3 class-distinct assignment on the v49 bias-folded mix.

exp509 showed +0.005/+0.015 assignment gains on the v48 mix with inferred
oracle groups. This applies the same label-free assignment to v49's mix (which
adds the label-free class-prior bias) — a genuinely new combination. Fresh
k=1/2/3 seeds, oracle + inferred groups. Research only (needs runtime groups).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/547_v49_assignment.py  # doctest: +SKIP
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

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Score assignment on v49 mix.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_547", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_547", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k]
            for k in sorted(base["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = z + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    bias = -np.log(np.clip(np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"], 1e-4, 1)) / 2.0
    bias -= bias.mean()
    Z = V + bias[None, :]
    report: dict[str, Any] = {}
    groups_oracle = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups_infer = m257.infer_groups(texts, 100)
    for gname, groups_all in [("oracle", groups_oracle), ("inferred", groups_infer)]:
        for k in (1, 2, 3):
            gs = ([g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
                  if gname == "oracle" else groups_all)
            vals_a, vals_s = [], []
            for s in range(8000, 8032):
                rows = m321.sample_k(gs, s, k)
                p = Z[rows].argmax(1).copy()
                vals_a.append(balanced_accuracy_score(y[rows], p))
                for g in gs:
                    gset = set(g.tolist())
                    sub = np.array([i for i, r in enumerate(rows) if int(r) in gset])
                    if len(sub) < 2 or len(sub) > 18:
                        continue
                    ri, ci = linear_sum_assignment(-Z[rows[sub]])
                    p[sub[ri]] = ci
                vals_s.append(balanced_accuracy_score(y[rows], p))
            key = f"{gname}_k{k}"
            report[key] = {"argmax": float(np.mean(vals_a)), "assign": float(np.mean(vals_s))}
            print(f"{key}: argmax={np.mean(vals_a):.6f} assign={np.mean(vals_s):.6f} "
                  f"delta={np.mean(vals_s)-np.mean(vals_a):+.6f}", flush=True)
    p = OUT / "v49_assignment_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
