#!/usr/bin/env python3
"""Pick the best exp505/506 self-training candidate for the exact canonical gate.

LOCAL ONLY (no training, no Kaggle writes).  Reads the two final reports, selects
the candidate with the highest canonical gate among those passing all F1/F2/F3
guards (fallback: highest gate overall), copies its OOF verbatim to
``assets/outputs/pseudolabel_oof.npy`` and persists an auditable verdict.  This
is a reporting/selection step for the required exact gate command, not a
promotion: only a stability-passing candidate may ever be called a win.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/505_crossfamily.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically write a JSON report.

    Args:
        path: destination path.
        obj: JSON-serializable dictionary.

    Returns:
        None.
    """
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    """Select and copy the best candidate OOF; persist the selection.

    Returns:
        0 on success, 2 if no candidate report exists.
    """
    candidates: list[dict[str, Any]] = []
    for prefix in ("505", "506"):
        p = OUT / f"{prefix}_final_report.json"
        if not p.exists():
            continue
        rep = json.loads(p.read_text())
        for key, guard in rep.get("gates", {}).items():
            oof = OUT / f"{prefix}_{key.replace('/', '_')}_oof.npy"
            if not oof.exists():
                continue
            candidates.append({
                "family": prefix,
                "key": key,
                "oof": str(oof.relative_to(ROOT)),
                "gate": float(guard["gate"]),
                "gain": float(guard["gain"]),
                "outer0": float(guard["outer0"]),
                "corr": float(guard["corr"]),
                "all_guards_pass": bool(guard["all_guards_pass"]),
                "primary": key == rep.get("primary_key"),
                "stability_winners": rep.get("stability", {}).get(key, {}).get("winners", []),
            })
    if not candidates:
        print("NO CANDIDATE REPORTS", file=sys.stderr)
        return 2

    passing = [c for c in candidates if c["all_guards_pass"]]
    pool = passing or candidates
    best = max(pool, key=lambda c: c["gate"])
    dest = OUT / "pseudolabel_oof.npy"
    shutil.copyfile(ROOT / best["oof"], dest)
    report = {
        "n_candidates": len(candidates),
        "n_guard_passing": len(passing),
        "selected": best,
        "selection_rule": "highest canonical gate among F1/F2/F3-passing candidates (fallback: highest gate); reporting only, never auto-promotion",
        "all_candidates": sorted(candidates, key=lambda c: c["gate"], reverse=True),
    }
    atomic_json(OUT / "pseudolabel_crossfamily_verdict.json", report)
    print(json.dumps(best, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
