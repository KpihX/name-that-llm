#!/usr/bin/env python3
"""Pre-declared: a class-prior bias robust to the zsum-vs-stack base gap.

exp551: zsum-derived bias helps zsum base but hurts stack base. exp552: stack-
derived bias helps stack but has lower canonical gate. This derives the bias
from the AVERAGE of both proxies' predicted class marginals and evaluates on
both bases plus the canonical gate. If it improves both, it is a deployable
candidate robust to the unknown real kernel base. Pre-declared λ grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/553_robust_bias.py  # doctest: +SKIP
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
LAMS = (1.0, 2.0, 4.0, 8.0)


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
    """Test a base-robust class-prior bias.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_553", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y = ctx["y"]
    bases = {"zsum": z, "stack": sk}
    mixes = {n: B + 0.02671 * fam + 0.07963 * glm for n, B in bases.items()}
    pcs = {n: np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"] for n, V in mixes.items()}
    pc_avg = 0.5 * (pcs["zsum"] + pcs["stack"])
    report: dict[str, Any] = {}
    for lam in LAMS:
        bias = -np.log(np.clip(pc_avg, 1e-4, 1)) / (1.0 + lam)
        bias -= bias.mean()
        vals = {}
        for n, V in mixes.items():
            Z = V + bias[None, :]
            p0, p1 = V.argmax(1), Z.argmax(1)
            for k in (2,):
                gs = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
                a = float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                             p0[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)]))
                bb = float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                              p1[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)]))
                vals[f"{n}_k{k}"] = {"base": a, "bias": bb, "delta": bb - a}
        # canonical gate with bias folded into GLM（zsum-style candidate）
        gb = glm + bias[None, :]
        g = cg.guarded_accept(gb, f"robustbias_l{lam}", ctx, bctx)
        trial = dict(bctx["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        report[f"l{lam}"] = {"bases": vals, "guard_pass": g["all_guards_pass"], "gate": float(gate)}
        print(f"l{lam}: " + " ".join(f"{n}={vals[n]['delta']:+.4f}" for n in vals)
              + f" guard={g['all_guards_pass']} gate={gate:.6f}", flush=True)
    p = OUT / "robust_bias_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
