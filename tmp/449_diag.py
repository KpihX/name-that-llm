#!/usr/bin/env python3
"""Post-hoc diagnostics for exp449 (light local CPU, no gate claims).

Compares the triplet-trained centred / plain logits against the exp412
ModernBERT OOF signal and the frozen gate reference, reports per-fold argmax
BA, outer0 and cross-signal correlations.  Runs after tmp/449_collect.py.

Examples::

    .venv/bin/python tmp/449_diag.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ctx = cg.context()
    y, folds = ctx["y"], ctx["folds"]
    base = cg.baseline(ctx)
    ref = base["base_reference"]
    sigs: dict[str, np.ndarray] = {}
    for tag in ("center", "plain"):
        p = OUT / f"449_{tag}_logits.npy"
        if p.exists():
            a = np.load(p)
            if a.shape == (ctx["N"], cg.K) and np.isfinite(a).all():
                sigs[tag] = a
    if not sigs:
        print("no 449 logits available yet", file=sys.stderr)
        return 2
    old_path = OUT / "modernbert_oof_logits.npy"
    if old_path.exists():
        old = np.load(old_path)
        if old.shape == (ctx["N"], cg.K):
            sigs["exp412_modernbert"] = old
    report: dict[str, dict] = {}
    for name, arr in sigs.items():
        z = cg.normz(arr)
        report[name] = {
            "outer0_argmax_ba": float((arr[ctx["m0"]].argmax(1) == y[ctx["m0"]]).mean()),
            "full_argmax_ba": float((arr.argmax(1) == y).mean()),
            "per_fold_argmax_ba": {
                str(f): float((arr[np.where(folds == f)[0]].argmax(1) ==
                               y[np.where(folds == f)[0]]).mean())
                for f in range(5)
            },
            "corr_to_gate_reference": float(np.corrcoef(z.ravel(), ref.ravel())[0, 1]),
            "corr_to_exp412": (
                float(np.corrcoef(z.ravel(), cg.normz(sigs["exp412_modernbert"]).ravel())[0, 1])
                if "exp412_modernbert" in sigs and name != "exp412_modernbert" else None
            ),
        }
    if "center" in sigs and "plain" in sigs:
        report["center_vs_plain_corr"] = float(np.corrcoef(
            cg.normz(sigs["center"]).ravel(), cg.normz(sigs["plain"]).ravel())[0, 1])
    atomic_json(OUT / "449_diag.json", {"signals": report})
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
