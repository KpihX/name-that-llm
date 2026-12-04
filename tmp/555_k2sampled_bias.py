#!/usr/bin/env python3
"""Pre-declared: class-prior bias derived from k=2 sampled rows (deployment regime).

v49's bias uses all 2699 OOF predicted marginals. The hidden test has 1-3
passages per prompt, so deployment is k=2 sampled. This derives the bias from
predicted marginals over k=2 sampled rows (16 seeds averaged) — a deployment-
matched statistic. Pre-declared λ grid; fresh k1/2/3, canonical guard + gate_nm.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/555_k2sampled_bias.py  # doctest: +SKIP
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
LAMS = (1.0, 2.0, 4.0)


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
    """Test k=2-sampled-regime bias.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_555", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = z + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    groups2 = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    counts = np.zeros(cg.K, dtype=float)
    for s in range(16):
        rows = m321.sample_k(groups2, s, 2)
        counts += np.bincount(V[rows].argmax(1), minlength=cg.K)
    pc = counts / counts.sum()
    report: dict[str, Any] = {"pc": pc.tolist()}
    for lam in LAMS:
        bias = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + lam)
        bias -= bias.mean()
        gb = glm + bias[None, :]
        g = cg.guarded_accept(gb, f"k2bias_l{lam}", ctx, bctx)
        trial = dict(bctx["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        Z = V + bias[None, :]
        p0, p1 = V.argmax(1), Z.argmax(1)
        vals = {}
        for k in (1, 2, 3):
            gs = [gg for f in range(5) for gg in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
            vals[f"k{k}"] = {
                "base": float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                                 p0[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)])),
                "bias": float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                                 p1[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)])),
            }
        key = f"l{lam}"
        report[key] = {"guard_pass": g["all_guards_pass"], "gate": float(gate), "fresh": vals}
        print(f"{key}: guard={g['all_guards_pass']} gate={gate:.6f} "
              + " ".join(f"k{k}:{vals[f'k{k}']['base']:.4f}->{vals[f'k{k}']['bias']:.4f}" for k in (1, 2, 3)), flush=True)
    p = OUT / "k2sampled_bias_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
