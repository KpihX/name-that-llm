#!/usr/bin/env python3
"""Pre-declared base-confidence-gated v47 delta.

When the frozen base stack is confident, the FAM+GLM delta may be less useful;
when it is uncertain, the orthogonal delta may help more. This tests a
label-free per-row gate: delta weight = 1 + gamma*(1 - base_conf), where
base_conf is the base's own max-softmax confidence. Pre-declared gamma grid
{0.25, 0.5, 1.0}; full blocking guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/502_base_conf_gate.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
GAMMAS = (0.25, 0.5, 1.0)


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
    """Score base-confidence-gated v47 variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_502", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    delta = 0.02671 * fam + 0.07963 * glm
    conf = softmax(zbase, axis=1).max(1)
    print(f"base conf mean={conf.mean():.4f} min={conf.min():.4f} max={conf.max():.4f}", flush=True)
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    y = ctx["y"]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    report: dict[str, Any] = {"base_fresh": fresh(zbase.argmax(1)), "v47_fresh": fresh((zbase + delta).argmax(1))}
    print(f"base fresh={report['base_fresh']:.6f} v47 fresh={report['v47_fresh']:.6f}", flush=True)
    for gamma in GAMMAS:
        Z = zbase + (1.0 + gamma * (1.0 - conf))[:, None] * delta
        g = cg.guarded_accept(Z, f"bconf{gamma}", ctx, base)
        report[f"g{gamma}"] = {"guard": g, "fresh": fresh(Z.argmax(1))}
        print(f"gamma={gamma} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F3={g['F3']} fresh={report[f'g{gamma}']['fresh']:.6f}", flush=True)
    p = OUT / "base_conf_gate_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
