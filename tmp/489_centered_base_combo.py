#!/usr/bin/env python3
"""Pre-declared search: add one centered base signal to the FAM+GLM combo.

exp425 produced label-free group-centered versions of each of the 12 base
signals (k=100/150). The FAM+GLM pair is the current best deployable gate
(0.768475). This tests whether any single centered base signal adds orthogonal
decision mass on top of that pair. Cross-fit gate only; no eval tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/489_centered_base_combo.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")


def main() -> None:
    """Run the pre-declared centered-base addition search.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    trial0 = dict(base["signals"])
    trial0["FAM"], trial0["GLM"] = fam, glm
    g0, _ = cg.gate_nm(trial0, ctx)
    print(f"FAM+GLM base gate={g0:.6f}", flush=True)
    results: list[dict[str, Any]] = []
    for p in sorted(OUT.glob("425_c*_k*.npy")):
        arr = np.load(p)
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            continue
        trial = dict(trial0)
        trial[p.stem] = cg.normz(arr)
        gate, _ = cg.gate_nm(trial, ctx)
        row = {"name": p.stem, "gate": float(gate), "gain_vs_famglm": float(gate - g0)}
        results.append(row)
        print(f"{p.stem:24s} gate={gate:.6f} delta={gate - g0:+.6f}", flush=True)
    results.sort(key=lambda r: r["gate"], reverse=True)
    r = OUT / "centered_base_combo_meta.json"
    t = r.with_suffix(".json.tmp")
    t.write_text(json.dumps({"base_famglm": float(g0), "results": results}, indent=2) + "\n")
    t.replace(r)
    print("BEST:", results[0] if results else None, flush=True)


if __name__ == "__main__":
    main()
