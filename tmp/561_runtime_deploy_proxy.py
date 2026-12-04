#!/usr/bin/env python3
"""Faithful deployment simulation: runtime label-free prior bias, per base.

The v49 notebook derives bias from the PREDICTED MARGINAL OF THE DEPLOYMENT MIX
at runtime (``V.argmax`` on the test rows), so it adapts to whatever base the
kernel actually produces. Earlier local checks (559/560) applied a FIXED OOF-
derived bias to both bases, which is NOT faithful. This simulates deployment
correctly: for each candidate base, compute its own runtime marginal, derive
bias = gamma * (-log(p_c) - mean), apply, and score k=2 BA with FIXED weights.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/561_runtime_deploy_proxy.py  # doctest: +SKIP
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
WF, WG = 0.02671, 0.07963
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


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
    """Simulate runtime-derived bias on both bases.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_561", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y = ctx["y"]
    groups = [gg for f in range(5) for gg in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    seeds = list(range(8000, 8064))
    rows = [m321.sample_k(groups, s, 2) for s in seeds]
    report: dict[str, Any] = {"gammas": {}}
    for gamma in GAMMAS:
        row = {}
        for name, B in [("zsum", z), ("stack", sk)]:
            Vb = B + WF * fam + WG * glm
            pc = np.bincount(Vb.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
            raw = -np.log(np.clip(pc, 1e-4, 1.0))
            bias = gamma * (raw - raw.mean())
            p = (Vb + bias[None, :]).argmax(1)
            row[name] = float(np.mean([balanced_accuracy_score(y[rr], p[rr]) for rr in rows]))
        row["worst"] = min(row.values())
        report["gammas"][f"g{gamma}"] = row
        print(f"gamma={gamma:4.2f} zsum={row['zsum']:.6f} stack={row['stack']:.6f} "
              f"worst={row['worst']:.6f}", flush=True)
    p = OUT / "runtime_deploy_proxy_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
