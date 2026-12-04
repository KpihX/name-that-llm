#!/usr/bin/env python3
"""First-pass audit of every (2699,18) OOF artifact in assets/outputs.

286 OOF npy files are not named in docs/STATE.md. This screens all of them
with cheap, honest checks: F1 (outer0 argmax BA < 0.75), F2 (correlation to
the frozen reference < 0.88), and k=2 BA delta of the v48 fixed-weight deploy
mix when the candidate is added with a pre-declared small weight (0.10).
Only shortlisted candidates with clean guards and a positive delta deserve a
full canonical gate_nm + stability run. No tuning is done here.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/563_oof_audit.py  # doctest: +SKIP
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
    """Screen all OOF artifacts and write a ranked shortlist.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_563", "321_k3_decoder_sweep.py")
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
    ref = cg.normz(z).ravel()
    outer0 = np.where(folds == 0)[0]
    base_ba = float(np.mean([balanced_accuracy_score(y[rr], V0.argmax(1)[rr]) for rr in rows]))
    results: list[dict[str, Any]] = []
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
        p0 = v.argmax(1)
        o0 = float(balanced_accuracy_score(y[outer0], p0[outer0]))
        corr = float(np.corrcoef(v.ravel(), ref)[0, 1])
        p2 = (V0 + WC * v).argmax(1)
        ba = float(np.mean([balanced_accuracy_score(y[rr], p2[rr]) for rr in rows]))
        results.append({"file": p.name, "outer0": o0, "corr": corr,
                        "combo": ba, "delta": ba - base_ba,
                        "guard": bool(o0 < 0.75 and corr < 0.88)})
    results.sort(key=lambda r: r["delta"], reverse=True)
    clean = [r for r in results if r["guard"] and r["delta"] > 0.0005]
    report = {"base_ba": base_ba, "screened": len(results),
              "clean_positive": len(clean), "top": clean[:30]}
    p = OUT / "oof_audit_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)
    print(f"base={base_ba:.6f} screened={len(results)} clean_positive={len(clean)}", flush=True)
    for r in clean[:15]:
        print(f"  {r['file']:52s} o0={r['outer0']:.4f} corr={r['corr']:.3f} "
              f"delta={r['delta']:+.6f}", flush=True)


if __name__ == "__main__":
    main()
