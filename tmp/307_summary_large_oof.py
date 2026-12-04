#!/usr/bin/env python3
"""Consolidate guard + combo results into assets/outputs/large_oof_mining_meta.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def atomic_json(path: Path, obj: dict) -> None:
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def main() -> None:
    dec = json.loads((OUT / "large_oof_decode_meta.json").read_text())
    rows = []
    for d in dec["decoded"]:
        name = d["signal"]
        g = json.loads((OUT / f"canonical_gate_{name}.json").read_text())["guard"]
        rows.append(
            {
                "signal": name,
                "source_key": d["source_key"],
                "scenario": d["scenario"],
                "decoded_shape": d["decoded_shape"],
                "argmax_ba_full": d["argmax_ba_full"],
                "outer0": g["outer0"],
                "corr": g["corr"],
                "gate": g["gate"],
                "gain": g["gain"],
                "F1": g["F1"],
                "F2": g["F2"],
                "F3": g["F3"],
                "all_guards_pass": g["all_guards_pass"],
            }
        )
    combo_path = OUT / "large_oof_combo_meta.json"
    combos = json.loads(combo_path.read_text()) if combo_path.exists() else None
    best = sorted(rows, key=lambda r: -r["gain"])[:5]
    top_combos = []
    if combos:
        top_combos = sorted(
            [(k, v["gate"]) for k, v in combos["combos"].items()],
            key=lambda kv: -kv[1],
        )[:10]
    meta = {
        "task": "§41 — large (skipped by <=20 MB rule) OOF guards + PB115 combos",
        "source": dec["source"],
        "checksums": dec["checksums"],
        "axis0_semantics": dec["axis0_semantics"],
        "n_decoded": len(rows),
        "n_guards_pass": sum(r["all_guards_pass"] for r in rows),
        "results": rows,
        "top5_by_gain": [r["signal"] for r in best],
        "combos_present": combos is not None,
        "top10_combos": top_combos,
    }
    atomic_json(OUT / "large_oof_mining_meta.json", meta)
    print(
        json.dumps(
            {
                "n_decoded": meta["n_decoded"],
                "n_guards_pass": meta["n_guards_pass"],
                "top5_by_gain": [(r["signal"], round(r["gain"], 9)) for r in best],
                "top10_combos": [(k, round(v, 9)) for k, v in top_combos],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
