#!/usr/bin/env python3
"""Pre-declared logit-clipping robustness test on the deployed v47 mix.

The v47 z-sum can produce extreme logits from one dominant signal. Clipping
each signal's z to [-c, c] before summing is a label-free robustness transform
that is deployable as a post-process. Pre-declared c grid {1, 2, 3}; full
blocking guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/506_v47_logit_clip.py  # doctest: +SKIP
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
CLIPS = (1.0, 2.0, 3.0)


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
    """Score clipped v47 variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_506", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    y = ctx["y"]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    report: dict[str, Any] = {}
    for c in CLIPS:
        zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * np.clip(base["signals"][k], -c, c) for k in keys)
        Z = zbase + 0.02671 * np.clip(fam, -c, c) + 0.07963 * np.clip(glm, -c, c)
        g = cg.guarded_accept(Z, f"clip{c}", ctx, base)
        f = fresh(Z.argmax(1))
        report[f"c{c}"] = {"guard": g, "fresh": f}
        print(f"clip={c} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F3={g['F3']} fresh={f:.6f}", flush=True)
    p = OUT / "v47_logit_clip_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
