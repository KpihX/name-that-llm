#!/usr/bin/env python3
"""Guard-test the 37 q35_oof readout components x 3 configs (never done as a bank)."""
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
    ids, classes = z["ids"].tolist(), [str(c) for c in z["classes"]]
    names = [str(c) for c in z["component_names"]]
    assert classes == cg.CLASSES, "class order mismatch"
    results = []
    for j, name in enumerate(names):
        for cfg in range(3):
            a = z["components"][j, cfg]
            q = np.full((ctx["N"], 18), np.nan)
            for i, sid in enumerate(ids):
                q[id2row[str(sid)]] = a[i]
            if not np.isfinite(q).all():
                continue
            label = f"q35_{name}_c{cfg}"
            g = cg.guarded_accept(q, label, ctx)
            results.append({"name": label, "outer0": g["outer0"], "corr": g["corr"],
                            "gain": g["gain"], "gate": g["gate"], "pass": g["all_guards_pass"]})
            if g["all_guards_pass"]:
                p = OUT / f"q35bank_{label}.npy"
                t = p.with_suffix(".npy.tmp")
                with t.open("wb") as fh:
                    np.save(fh, q)
                t.replace(p)
    passing = sorted([r for r in results if r["pass"]], key=lambda r: -r["gain"])
    print("TOTAL", len(results), "PASSING", len(passing))
    for r in passing[:12]:
        print("PASS", r["name"], "gain", round(r["gain"], 6), "gate", round(r["gate"], 6))
    meta = OUT / "q35_bank_mine_meta.json"
    t = meta.with_suffix(".json.tmp")
    t.write_text(json.dumps({"total": len(results), "passing": passing, "all": results}, indent=2) + "\n")
    t.replace(meta)


if __name__ == "__main__":
    main()
