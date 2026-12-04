#!/usr/bin/env python3
"""Find genuinely orthogonal additive OOF signals among the clean-positive set.

exp563's top hits were dominated by a contaminated family (kokatrn) and by
duplicates of base signals (q14b/pool14b, corr 0.75-0.79). This re-screens all
(2699,18) OOF artifacts requiring max |corr| to every frozen base signal < 0.35
(genuinely new information), outer0 < 0.75, and a positive fixed-weight k=2
delta at pre-declared w=0.10. Output is a shortlist for full gating.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/565_orthogonal_audit.py  # doctest: +SKIP
    Observed output (2026-12-04Z)::

        base=0.751367 orthogonal_positive=31
          lora14b_e2_centered_group_oof.npy  maxcorr=0.133 o0=0.174 delta=+0.017794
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
WF, WG, WC = 0.02671, 0.07963, 0.10
MAX_CORR = 0.35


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
    """Screen for orthogonal clean-positive OOF signals.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_565", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    V0 = z + WF * fam + WG * glm
    groups = [gg for f in range(5) for gg in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
    rows = [m321.sample_k(groups, s, 2) for s in range(8000, 8016)]
    outer0 = np.where(folds == 0)[0]
    baserefs = {k: cg.normz(a).ravel() for k, a in bctx["signals"].items()}
    p0 = V0.argmax(1)
    base_ba = float(np.mean([balanced_accuracy_score(y[rr], p0[rr]) for rr in rows]))
    clean: list[dict[str, Any]] = []
    for p in sorted(OUT.glob("*.npy")):
        try:
            a = np.load(p, mmap_mode="r")
            if a.shape != (ctx["N"], cg.K):
                continue
            v = cg.normz(np.asarray(a, dtype=np.float64))
            if not np.isfinite(v).all():
                continue
        except Exception:
            continue
        vv = v.ravel()
        maxc = max(float(abs(np.corrcoef(vv, r)[0, 1])) for r in baserefs.values())
        if maxc >= MAX_CORR:
            continue
        pv = v.argmax(1)
        o0 = float(balanced_accuracy_score(y[outer0], pv[outer0]))
        if o0 >= 0.75:
            continue
        p2 = (V0 + WC * v).argmax(1)
        ba = float(np.mean([balanced_accuracy_score(y[rr], p2[rr]) for rr in rows]))
        if ba <= base_ba + 0.0005:
            continue
        clean.append({"file": p.name, "max_corr": maxc, "outer0": o0,
                      "delta": ba - base_ba, "combo": ba})
    clean.sort(key=lambda r: r["delta"], reverse=True)
    report = {"base_ba": base_ba, "orthogonal_positive": len(clean), "top": clean[:40]}
    p = OUT / "orthogonal_audit_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)
    print(f"base={base_ba:.6f} orthogonal_positive={len(clean)}", flush=True)
    for r in clean[:20]:
        print(f"  {r['file']:50s} maxcorr={r['max_corr']:.3f} o0={r['outer0']:.3f} "
              f"delta={r['delta']:+.6f}", flush=True)


if __name__ == "__main__":
    main()
