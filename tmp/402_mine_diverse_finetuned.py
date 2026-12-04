#!/usr/bin/env python3
"""Decode + guard-test the never-gated diverse_oof/finetuned_oof component matrices.

Both npz files are locally present (excluded earlier only by download-size rule).
Ids align to official train; labels == CLASSES. Scatter each (2699,18) matrix by
id and run the canonical F1/F2/F3 guard. No tuning; report all, promote none.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

BASE = ROOT / "assets/inputs/new_oof5/lightning_large/name-that-llm-artifacts/ntl-oof-validation-cache"
OUT = ROOT / "assets/outputs"


def scatter(a: np.ndarray, ids: list[str], id2row: dict[str, int]) -> np.ndarray:
    q = np.full((len(id2row), 18), np.nan)
    for i, sid in enumerate(ids):
        q[id2row[sid]] = a[i]
    if not np.isfinite(q).all():
        raise ValueError("non-finite after id scatter")
    return q


def main() -> None:
    ctx = cg.context()
    id2row = ctx["id2row"]
    results = []
    for fname in ["diverse_oof", "finetuned_oof"]:
        z = np.load(BASE / f"{fname}.npz", allow_pickle=True)
        ids = z["ids"].tolist()
        labels = [str(x) for x in z["labels"]]
        assert labels == cg.CLASSES if hasattr(cg, "CLASSES") else len(labels) == 18
        names = [str(x) for x in z["component_names"]]
        cands: dict[str, np.ndarray] = {}
        for cfg in range(3):
            for key in ["nested", "nested_calibrated", "reference", "selected"]:
                cands[f"{fname}_{key}_{cfg}"] = scatter(z[key][cfg], ids, id2row)
        for j, name in enumerate(names):
            cands[f"{fname}_{name}_c1"] = scatter(z["components"][j, 1], ids, id2row)
            cands[f"{fname}_{name}_c2"] = scatter(z["components"][j, 2], ids, id2row)
        for name, a in cands.items():
            g = cg.guarded_accept(a, name, ctx)
            results.append({
                "name": name, "outer0": g["outer0"], "corr": g["corr"],
                "gain": g["gain"], "gate": g["gate"], "pass": g["all_guards_pass"],
            })
            if g["all_guards_pass"]:
                p = OUT / f"divfin_{name}.npy"
                t = p.with_suffix(".npy.tmp")
                with t.open("wb") as fh:
                    np.save(fh, a)
                t.replace(p)
        print(f"{fname}: {len(cands)} candidates tested", flush=True)
    passing = [r for r in results if r["pass"]]
    passing.sort(key=lambda r: -r["gain"])
    print("TOTAL", len(results), "PASSING", len(passing))
    for r in passing[:15]:
        print("PASS", r["name"], "gain", round(r["gain"], 6), "gate", round(r["gate"], 6))
    meta = OUT / "divfin_mine_meta.json"
    t = meta.with_suffix(".json.tmp")
    t.write_text(json.dumps({"total": len(results), "passing": passing, "all": results}, indent=2) + "\n")
    t.replace(meta)


if __name__ == "__main__":
    main()
