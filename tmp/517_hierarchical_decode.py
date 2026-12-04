#!/usr/bin/env python3
"""Pre-declared hierarchical family-then-class decoder on the v47 mix.

Instead of a flat 18-way argmax, first choose the 6-way family by summing the
v47 logits within each family, then argmax within that family. This is a
label-free structural decoder deployable as a tiny post-process. Pre-declared
family temperature grid on the family logits; fresh k=1/2 seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/517_hierarchical_decode.py  # doctest: +SKIP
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
FAMS = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
FAM_ID = np.array([next(i for i, f in enumerate(FAMS) if c.startswith(f)) for c in cg.CLASSES])
TEMPS = (0.5, 1.0, 2.0)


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
    """Score hierarchical family-then-class decoding.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_517", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {"flat_fresh": float(np.mean([
        balanced_accuracy_score(y[m321.sample_k(groups, s, 2)], Z.argmax(1)[m321.sample_k(groups, s, 2)])
        for s in range(8000, 8064)]))}
    print(f"flat fresh={report['flat_fresh']:.6f}", flush=True)
    for t in TEMPS:
        # family logit = max within family (best class evidence), scaled by t
        flog = np.zeros((len(Z), len(FAMS)), dtype=float)
        for fi in range(len(FAMS)):
            cols = np.where(FAM_ID == fi)[0]
            flog[:, fi] = Z[:, cols].max(1) / t
        chosen = flog.argmax(1)
        pred = Z.argmax(1).copy()
        for fi in range(len(FAMS)):
            rows = np.where(chosen == fi)[0]
            cols = np.where(FAM_ID == fi)[0]
            pred[rows] = cols[Z[rows][:, cols].argmax(1)]
        f = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                    pred[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))
        report[f"t{t}"] = f
        print(f"family_temp={t} hierarchical fresh={f:.6f} delta={f - report['flat_fresh']:+.6f}", flush=True)
    p = OUT / "hierarchical_decode_meta.json"
    tf = p.with_suffix(".json.tmp")
    tf.write_text(json.dumps(report, indent=2) + "\n")
    tf.replace(p)


if __name__ == "__main__":
    main()
