#!/usr/bin/env python3
"""Pre-declared broad scan of stored OOF matrices for complementarity to FAM+GLM.

Screens every finite (2699,18) OOF artifact by the CHEAP guards (F1 outer0 <
0.75, F2 corr < 0.5) before running the expensive cross-fit gate; then tests the
survivors as a third head added to the FAM+GLM pair. No eval-fold tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/491_broad_oof_scan.py  # doctest: +SKIP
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
CORR_MAX = 0.5


def main() -> None:
    """Run the broad OOF screening + FAM+GLM addition test.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    y, m0 = ctx["y"], ctx["m0"]
    ref = base["base_reference"]
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    trial0 = dict(base["signals"])
    trial0["FAM"], trial0["GLM"] = fam, glm
    g0, _ = cg.gate_nm(trial0, ctx)
    print(f"FAM+GLM gate={g0:.6f}", flush=True)

    screened: list[dict[str, Any]] = []
    for p in sorted(OUT.glob("*oof*.npy")):
        if p.stat().st_size < 100_000:
            continue
        try:
            arr = np.load(p, mmap_mode="r")
            if arr.shape != (ctx["N"], cg.K):
                continue
            a = np.asarray(arr, dtype=float)
        except Exception:  # noqa: BLE001 - skip unreadable artifacts
            continue
        if not np.isfinite(a).all():
            continue
        z = cg.normz(a)
        outer0 = float((z[m0].argmax(1) == y[m0]).mean())
        corr = float(np.corrcoef(z.ravel(), ref.ravel())[0, 1])
        if outer0 < 0.75 and corr < CORR_MAX:
            screened.append({"path": p.name, "outer0": outer0, "corr": corr})

    results: list[dict[str, Any]] = []
    for row in screened:
        z = cg.normz(np.load(OUT / row["path"]))
        trial = dict(trial0)
        trial[row["path"]] = z
        gate, _ = cg.gate_nm(trial, ctx)
        item = {**row, "gate": float(gate), "delta": float(gate - g0)}
        results.append(item)
        if gate > g0 + 1e-6:
            print(f"GAIN {row['path']:40s} gate={gate:.6f} delta={gate - g0:+.6f} "
                  f"outer0={row['outer0']:.4f} corr={row['corr']:.4f}", flush=True)
    results.sort(key=lambda r: r["gate"], reverse=True)
    print(f"screened={len(screened)} tested={len(results)}", flush=True)
    print("TOP:", [(r["path"], round(r["gate"], 6), round(r["delta"], 6)) for r in results[:5]], flush=True)
    dest = OUT / "broad_oof_scan_meta.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"base_gate": float(g0), "results": results}, indent=2) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
