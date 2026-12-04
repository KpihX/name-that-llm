#!/usr/bin/env python3
"""Pre-declared margin-gated blending on the v48 z-scored mix.

exp502 tested base-confidence gating on RAW deltas (failed guard). This tests a
cleaner margin gate on the V48 z-scored mix: scale the delta by a factor that
grows when the base's top-1/top-2 margin is small (uncertain rows benefit more
from the orthogonal correction). Pre-declared gamma grid; fresh paired-seed
comparison vs v48. Deployable as a tiny post-process if it improves k2 BA.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/524_v48_margin_gate.py  # doctest: +SKIP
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
GAMMAS = (0.1, 0.25, 0.5)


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
    """Score margin-gated v48 variants on fresh seeds.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_524", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    delta = 0.02671 * fam + 0.07963 * glm
    srt = np.sort(z, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    report: dict[str, Any] = {}
    y = ctx["y"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    v48 = fresh((z + delta).argmax(1))
    report["v48"] = v48
    print(f"v48 fresh={v48:.6f}", flush=True)
    for g in GAMMAS:
        scale = 1.0 + g * (1.0 / (1.0 + margin))
        Z = z + scale[:, None] * delta
        f = fresh(Z.argmax(1))
        report[f"g{g}"] = f
        print(f"gamma={g} fresh={f:.6f} delta={f - v48:+.6f}", flush=True)
    p = OUT / "v48_margin_gate_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
