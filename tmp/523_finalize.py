#!/usr/bin/env python3
"""exp523 local summariser: aggregate the frozen four-arm results into one report.

Reads only already-produced gate/stability/combo metas; computes nothing new and
never modifies a submission artifact.  Research-only closure record.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/523_finalize.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

ARMS = ["knnretr_raw_k5", "knnretr_raw_k20", "knnretr_fam_k5", "knnretr_fam_k20"]


def load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.time()
    report: dict[str, Any] = {
        "experiment": "523_knnretr",
        "predeclaration": "tmp/523_knnretr_predeclare.json",
        "gate_ref": cg.REF,
        "control_fam_glm": 0.768474711,
        "arms": {},
        "combo": load(OUT / "knnretr_combo_meta.json"),
        "generated_at_utc": time.strftime("%FT%TZ", time.gmtime()),
        "elapsed_s": 0.0,
    }
    for name in ARMS:
        g = load(OUT / f"{name}_gate.json")
        s = load(OUT / f"{name}_stability_meta.json")
        report["arms"][name] = {"gate": g, "stability": s}
        if g is not None:
            guard = g.get("guard", {})
            print(
                name,
                "outer0", guard.get("outer0"),
                "corr", guard.get("corr"),
                "gate", guard.get("gate"),
                "gain", guard.get("gain"),
                "F1/F2/F3", guard.get("F1"), guard.get("F2"), guard.get("F3"),
                flush=True,
            )
        if s is not None:
            print(f"  winners={s.get('winners')} stability_keys={sorted(s.keys())}", flush=True)
    c = report["combo"]
    if c is not None:
        print("control:", c.get("control", {}).get("gate"), "beats_control:", c.get("beats_control"), flush=True)
    report["elapsed_s"] = round(time.time() - t0, 3)
    p = OUT / "knnretr_final_report.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
