#!/usr/bin/env python3
"""Guard-test q35_oof aggregate matrices (nested/nested_calibrated/reference).

tmp/403 tested the 37 components x 3 configs but NOT these 3 aggregate keys.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

SRC = ROOT / "assets/inputs/oof_mirror/assets__inputs__q35_oof__oof_predictions.npz"
OUT = ROOT / "assets/outputs"


def main() -> None:
    ctx = cg.context()
    id2row = ctx["id2row"]
    z = np.load(SRC, allow_pickle=True)
    ids = z["ids"].tolist()
    results = []
    for key in ["nested", "nested_calibrated", "reference"]:
        for cfg in range(z[key].shape[0]):
            a = z[key][cfg]
            q = np.full((ctx["N"], 18), np.nan)
            for i, sid in enumerate(ids):
                q[id2row[str(sid)]] = a[i]
            if not np.isfinite(q).all():
                continue
            label = f"q35_{key}_{cfg}"
            g = cg.guarded_accept(q, label, ctx)
            results.append({"name": label, "outer0": g["outer0"], "corr": g["corr"],
                            "gain": g["gain"], "gate": g["gate"], "pass": g["all_guards_pass"]})
    passing = sorted([r for r in results if r["pass"]], key=lambda r: -r["gain"])
    print("TOTAL", len(results), "PASSING", len(passing))
    for r in passing:
        print("PASS", r["name"], "gain", round(r["gain"], 6), "gate", round(r["gate"], 6))
    for r in sorted(results, key=lambda r: -r["gain"])[:5]:
        print("TOP", r["name"], "gain", round(r["gain"], 6), "pass", r["pass"])
    meta = OUT / "q35_aggregates_meta.json"
    t = meta.with_suffix(".json.tmp")
    t.write_text(json.dumps({"total": len(results), "passing": passing, "all": results}, indent=2) + "\n")
    t.replace(meta)


if __name__ == "__main__":
    main()
