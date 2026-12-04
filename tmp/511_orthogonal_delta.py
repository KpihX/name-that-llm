#!/usr/bin/env python3
"""Pre-declared orthogonalization of the v47 delta against the base signals.

The FAM+GLM delta partly overlaps the 12 base signals' decision geometry. This
projects the delta onto the orthogonal complement of the base signals (row-wise,
via their span) before adding it, testing whether removing the shared component
makes the correction more additive. Pre-declared strength grid; full blocking
guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/511_orthogonal_delta.py  # doctest: +SKIP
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
ALPHAS = (0.25, 0.5, 1.0)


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
    """Score base-orthogonalized v47 deltas.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_511", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    delta = 0.02671 * fam + 0.07963 * glm
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    y = ctx["y"]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    report: dict[str, Any] = {"raw_fresh": fresh((zbase + delta).argmax(1))}
    print(f"raw v47 fresh={report['raw_fresh']:.6f}", flush=True)
    # Column-space projection of the delta onto the 12 base signal matrices,
    # computed globally (unsupervised, no eval labels).
    B = np.stack([base["signals"][k].ravel() for k in keys], axis=1)
    d = delta.ravel()
    proj = B @ np.linalg.lstsq(B, d, rcond=None)[0]
    resid = (d - proj).reshape(delta.shape)
    for alpha in ALPHAS:
        Z = zbase + alpha * resid + (1.0 - alpha) * 0.0
        g = cg.guarded_accept(Z, f"orth{alpha}", ctx, base)
        f = fresh(Z.argmax(1))
        report[f"a{alpha}"] = {"guard": g, "fresh": f}
        print(f"alpha={alpha} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F3={g['F3']} fresh={f:.6f}", flush=True)
    p = OUT / "orthogonal_delta_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
