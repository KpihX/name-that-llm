#!/usr/bin/env python3
"""Pre-declared family-uniform prior adjustment on the v48 mix.

exp530/531 used a full 18-vector bias (deployable +0.012, no canonical gate gain).
This tests a COARSER 6-family bias (6 params vs 18) — less likely to be driven to
zero by gate_nm's refit, and structurally matched to the competition's families.
Pre-declared lambda grid; fresh + canonical gate.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/534_family_uniform_prior.py  # doctest: +SKIP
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
FAMS = (("claude", 5), ("gemini", 4), ("glm", 2), ("gpt", 5), ("kimi", 1), ("qwen", 1))
FID = np.concatenate([np.full(n, i) for i, (_f, n) in enumerate(FAMS)])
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
    """Test family-uniform prior adjustments.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_534", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in sorted(base["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = z + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for lam in LAMS:
        Z = np.zeros_like(V)
        last_bfam = None
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            pred = V[tr].argmax(1)
            pfam = np.bincount(FID[pred], minlength=6).astype(float) / len(tr)
            ttrue = np.bincount(FID[y[tr]], minlength=6).astype(float) / len(tr)
            bfam = np.log(np.clip(ttrue, 1e-4, 1) / np.clip(pfam, 1e-4, 1)) / (1.0 + lam)
            last_bfam = bfam
            Z[te] = V[te] + bfam[FID][None, :]
        vals = {}
        for k in (1, 2, 3):
            gs = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, k)]
            vals[f"k{k}"] = float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                                    Z.argmax(1)[m321.sample_k(gs, s, k)])
                                           for s in range(8000, 8064)]))
        assert last_bfam is not None
        bsig = np.tile(cg.normz(last_bfam[FID][None, :]), (ctx["N"], 1))
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["BF"] = fam, glm, bsig
        gate, _ = cg.gate_nm(trial, ctx)
        report[f"l{lam}"] = {"fresh": vals, "gate": float(gate)}
        print(f"lam={lam} " + " ".join(f"k{k}={vals[f'k{k}']:.6f}" for k in (1, 2, 3))
              + f" gate={gate:.6f} (FAMGLM 0.768475)", flush=True)
    p = OUT / "family_uniform_prior_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
