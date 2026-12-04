#!/usr/bin/env python3
"""Pre-declared arithmetic-mean-of-probabilities mix of FAM and GLM.

v47 adds z-scored logits (geometric-mean / log-prob space, exp481 showed PoE
collapses to the z-sum). This tests the ARITHMETIC mean of the two signals'
softmax probabilities — a genuinely different combination — blended with the
frozen base at pre-declared weights. Full blocking guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/513_prob_arithmetic_mix.py  # doctest: +SKIP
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
WEIGHTS = (0.15, 0.30, 0.50)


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
    """Score arithmetic-probability FAM/GLM mixes.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_513", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    pbase = softmax(zbase, axis=1)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    pavg = 0.5 * softmax(fam, axis=1) + 0.5 * softmax(glm, axis=1)
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    y = ctx["y"]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    report: dict[str, Any] = {"base_fresh": fresh(zbase.argmax(1))}
    print(f"base fresh={report['base_fresh']:.6f}", flush=True)
    for w in WEIGHTS:
        ll = np.log(np.clip((1.0 - w) * pbase + w * pavg, 1e-12, 1))
        g = cg.guarded_accept(ll, f"pavg{w}", ctx, base)
        f = fresh(ll.argmax(1))
        report[f"w{w}"] = {"guard": g, "fresh": f}
        print(f"w={w} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F3={g['F3']} fresh={f:.6f}", flush=True)
    p = OUT / "prob_arithmetic_mix_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
