#!/usr/bin/env python3
"""Pre-declared: combine zsum-derived and stack-derived class-prior biases.

v49 uses zsum-derived λ=1 bias (gate 0.770988, transfers on zsum not stack).
exp552's stack-derived λ=4 bias transfers on stack but gate 0.7659. This folds
a weighted blend of both into GLM, testing whether one candidate can have gate
> v49 AND positive transfer on both proxies. Pre-declared blend α grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/556_combined_bias.py  # doctest: +SKIP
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
ALPHAS = (0.25, 0.5, 0.75)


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
    """Test blended zsum+stack biases.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_556", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y = ctx["y"]
    vz = z + 0.02671 * fam + 0.07963 * glm
    vs = sk + 0.02671 * fam + 0.07963 * glm
    pcz = np.bincount(vz.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    pcs = np.bincount(vs.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    bz = -np.log(np.clip(pcz, 1e-4, 1)) / 2.0
    bs = -np.log(np.clip(pcs, 1e-4, 1)) / 5.0
    bz, bs = bz - bz.mean(), bs - bs.mean()
    report: dict[str, Any] = {}
    for alpha in ALPHAS:
        bias = (1 - alpha) * bz + alpha * bs
        bias -= bias.mean()
        gb = glm + bias[None, :]
        g = cg.guarded_accept(gb, f"combias_a{alpha}", ctx, bctx)
        trial = dict(bctx["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        vals = {}
        for name, V in [("zsum", vz), ("stack", vs)]:
            Z = V + bias[None, :]
            p0, p1 = V.argmax(1), Z.argmax(1)
            gs = [gg for f in range(5) for gg in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
            vals[f"{name}_k2"] = {
                "base": float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, 2)],
                                                                 p0[m321.sample_k(gs, s, 2)]) for s in range(8000, 8064)])),
                "bias": float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, 2)],
                                                                 p1[m321.sample_k(gs, s, 2)]) for s in range(8000, 8064)])),
            }
        key = f"a{alpha}"
        report[key] = {"guard_pass": g["all_guards_pass"], "gate": float(gate), "bases": vals}
        print(f"{key}: guard={g['all_guards_pass']} gate={gate:.6f} "
              + " ".join(f"{n}:{v['bias']-v['base']:+.4f}" for n, v in vals.items()), flush=True)
    p = OUT / "combined_bias_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
