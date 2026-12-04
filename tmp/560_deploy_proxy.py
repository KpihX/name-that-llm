#!/usr/bin/env python3
"""Deployment-fixed-weight k=2 proxy table across submitted decision layers.

The canonical gate_nm re-optimizes signal weights per fold on fit rows, but the
deployed notebooks use FIXED pre-declared weights (0.02671 FAM / 0.07963 GLM).
This computes k=2 balanced accuracy with those FIXED weights for the base-only,
FAM-only, GLM-only, v48 (z-scored FAM+GLM) and v49 (bias-folded GLM) layers on
BOTH candidate bases (zsum and stack). Bias statistics are label-free (derived
from predicted marginals), so they are legitimately transductive.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/560_deploy_proxy.py  # doctest: +SKIP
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
    """Compute the fixed-weight deployment proxy table.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_560", "321_k3_decoder_sweep.py")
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
    V = z + WF * fam + WG * glm
    pc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    raw = -np.log(np.clip(pc, 1e-4, 1.0))
    raw -= raw.mean()
    layers = {
        "base_only": (0.0, 0.0, np.zeros(cg.K)),
        "fam_only": (WF, 0.0, np.zeros(cg.K)),
        "glm_only": (0.0, WG, np.zeros(cg.K)),
        "v48": (WF, WG, np.zeros(cg.K)),
        "v49_g0.50": (WF, WG, 0.50 * raw),
        "v49_g0.75": (WF, WG, 0.75 * raw),
        "v49_g1.25": (WF, WG, 1.25 * raw),
    }
    report: dict[str, Any] = {"pc": pc.tolist(), "layers": {}}
    for label, (wf, wg, bias) in layers.items():
        row = {}
        for name, B in [("zsum", z), ("stack", sk)]:
            Vb = B + wf * fam + wg * glm
            p = (Vb + bias[None, :]).argmax(1)
            rows = [m321.sample_k(groups, s, 2) for s in seeds]
            row[name] = float(np.mean([balanced_accuracy_score(y[rr], p[rr]) for rr in rows]))
        row["worst"] = min(row.values())
        report["layers"][label] = row
        print(f"{label:12s} zsum={row['zsum']:.6f} stack={row['stack']:.6f} "
              f"worst={row['worst']:.6f}", flush=True)
    p = OUT / "deploy_proxy_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
