#!/usr/bin/env python3
"""Pre-declared sweep of class-prior bias strength gamma > 0.5.

v49 uses bias = -log(predicted_marginal)/(1+lam) with lam=1, i.e. gamma=0.5.
All earlier sweeps (exp551/552/553/555/556) explored lam>=1, hence gamma<=0.5.
The contraction toward the (exactly uniform) true class prior at gamma>0.5 was
never tested. This sweeps gamma in [0.25, 2.0] on the zsum-derived marginal,
folds the bias into GLM, and reports canonical gate + k=2 BA on BOTH deployable
bases (zsum and stack) to check transfer. No tuning beyond the pre-declared grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/559_bias_gamma_sweep.py  # doctest: +SKIP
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
GAMMAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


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
    """Sweep gamma and report gate plus both-base k=2 transfer.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_559", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    sk = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y = ctx["y"]
    V = z + 0.02671 * fam + 0.07963 * glm
    pc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    raw = -np.log(np.clip(pc, 1e-4, 1.0))
    raw -= raw.mean()
    groups = [gg for f in range(5) for gg in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {"pc": pc.tolist(), "gammas": {}}
    for gamma in GAMMAS:
        bias = gamma * raw
        gb = glm + bias[None, :]
        g = cg.guarded_accept(gb, f"gamma{gamma}", ctx, bctx)
        trial = dict(bctx["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        bases = {}
        for name, B in [("zsum", z), ("stack", sk)]:
            Vb = B + 0.02671 * fam + 0.07963 * glm
            p0 = Vb.argmax(1)
            p1 = (Vb + bias[None, :]).argmax(1)
            vals = []
            for s in range(8000, 8064):
                rows = m321.sample_k(groups, s, 2)
                vals.append((balanced_accuracy_score(y[rows], p0[rows]),
                             balanced_accuracy_score(y[rows], p1[rows])))
            a = np.array(vals)
            bases[name] = {"base": float(a[:, 0].mean()), "bias": float(a[:, 1].mean()),
                           "delta": float((a[:, 1] - a[:, 0]).mean())}
        key = f"g{gamma}"
        report["gammas"][key] = {"gate": float(gate), "guards": g["all_guards_pass"],
                                 "outer0": float(g["outer0"]), "gain": float(g["gain"]),
                                 "bases": bases}
        print(f"{key}: gate={gate:.6f} guards={g['all_guards_pass']} "
              + " ".join(f"{n}:{v['delta']:+.4f}" for n, v in bases.items()), flush=True)
    p = OUT / "bias_gamma_sweep_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
