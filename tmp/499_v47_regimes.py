#!/usr/bin/env python3
"""Pre-declared k=1/2/3 regime evaluation of the deployed v47 mix.

The hidden test holds 1-3 passages per unseen prompt. exp479 showed the frozen
base weights are k=2-optimal. This checks the DEPLOYED v47 mix (base +
0.02671*FAM + 0.07963*GLM) at all three regimes with fresh seeds, using the
identity decoder and the label-free k-group sampler. If k=1 (most common test
regime) degrades materially, a different mix weight may be needed; otherwise
v47 is regime-robust.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/499_v47_regimes.py  # doctest: +SKIP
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
K_REGIMES = (1, 2, 3)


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
    """Score v47 mix at k=1/2/3 on fresh seeds.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_499", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    preds = {
        "base": zbase.argmax(1),
        "v47": (zbase + 0.02671 * fam + 0.07963 * glm).argmax(1),
    }
    y = ctx["y"]
    report: dict[str, Any] = {}
    for k in K_REGIMES:
        groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
        report[f"k{k}"] = {}
        for name, p in preds.items():
            vals = [balanced_accuracy_score(y[m321.sample_k(groups, s, k)], p[m321.sample_k(groups, s, k)])
                    for s in range(8000, 8064)]
            report[f"k{k}"][name] = float(np.mean(vals))
            print(f"k={k} {name:5s} BA={np.mean(vals):.6f}", flush=True)
        d = report[f"k{k}"]["v47"] - report[f"k{k}"]["base"]
        print(f"k={k} v47 gain={d:+.6f}", flush=True)
    p = OUT / "v47_regimes_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
