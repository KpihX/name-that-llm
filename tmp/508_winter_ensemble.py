#!/usr/bin/env python3
"""Pre-declared ensemble of the 41 audited winter OOFs.

Each winter artifact failed F3 individually (+0.0042 best). Their average may
still carry a different orthogonal direction than any single one. This builds
equal-weight ensembles of the top-K by singleton gain (pre-declared K=5/10/41)
and gates them, alone and with FAM+GLM.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/508_winter_ensemble.py  # doctest: +SKIP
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
TOP_K = (5, 10, 41)


def main() -> None:
    """Score equal-weight winter ensembles.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    paths = sorted(OUT.glob("winter2_*_oof.npy")) + sorted(OUT.glob("winter_*_oof.npy"))
    seen: set[str] = set()
    rows: list[tuple[float, Path]] = []
    for p in paths:
        if p.name in seen:
            continue
        seen.add(p.name)
        a = np.load(p)
        if a.shape != (ctx["N"], cg.K) or not np.isfinite(a).all():
            continue
        g = cg.guarded_accept(a, p.stem, ctx, base)
        rows.append((g["gain"], p))
    rows.sort(key=lambda r: r[0], reverse=True)
    print(f"audited {len(rows)} winter OOFs, best singleton gain {rows[0][0]:+.6f}", flush=True)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    report: dict[str, Any] = {}
    for k in TOP_K:
        subset = rows[:k]
        zs = [cg.normz(np.load(p)) for _, p in subset]
        mean = np.mean(zs, axis=0)
        g = cg.guarded_accept(mean, f"winter_top{k}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["W"] = fam, glm, mean
        combo, _ = cg.gate_nm(trial, ctx)
        report[f"top{k}"] = {"guard": g, "combo_gate": float(combo)}
        print(f"top{k:2d}: gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F1={g['F1']} F2={g['F2']} F3={g['F3']} "
              f"FAMGLM_combo={combo:.6f}", flush=True)
    p = OUT / "winter_ensemble_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
