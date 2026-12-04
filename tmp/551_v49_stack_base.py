#!/usr/bin/env python3
"""Pre-declared: v49 bias gain on the kernel-style stack base.

v49's z-mix base is the weighted z-score sum of 12 signals. The actual kernel
base is closer to `oof_stack_logits.npy` (the full stack's OOF logits). This
tests whether the λ=1 class-bias gain transfers when applied to the z-scored
stack logits — a more faithful deployment proxy. Fresh k=1/2/3 seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/551_v49_stack_base.py  # doctest: +SKIP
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
    """Test bias gain on stack-logit base.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_551", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k]
            for k in sorted(base["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y = ctx["y"]
    report: dict[str, Any] = {}
    for bname, B in [("zsum", z), ("stack", cg.normz(np.load(OUT / "oof_stack_logits.npy")))]:
        V = B + 0.02671 * fam + 0.07963 * glm
        pc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
        bias = -np.log(np.clip(pc, 1e-4, 1)) / 2.0
        bias -= bias.mean()
        Z = V + bias[None, :]
        for k in (1, 2, 3):
            gs = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
            p0, p1 = V.argmax(1), Z.argmax(1)
            a = float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                        p0[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)]))
            b = float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                        p1[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)]))
            key = f"{bname}_k{k}"
            report[key] = {"base": a, "bias": b}
            print(f"{bname} k{k}: base={a:.6f} bias={b:.6f} delta={b - a:+.6f}", flush=True)
    p = OUT / "v49_stack_base_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
