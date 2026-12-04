#!/usr/bin/env python3
"""F1/F2/F3 guard for the mined OOF signals, sharing one frozen baseline reproduction.

Uses the canonical_gate API (same guarded_accept() as the CLI entry point) and writes
the same per-signal JSON schema to assets/outputs/canonical_gate_<name>.json plus the
consolidated audit assets/outputs/olmo2_native24_mining_meta.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
NAMES = [
    "q8native24_plain",
    "q8native24_center",
    "wemm4_plain",
    "wemm4_center",
    "tailstress_plain",
    "lora24_center2",
]


def atomic_json(path: Path, obj: dict) -> None:
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def main() -> None:
    t0 = time.time()
    ctx = cg.context()
    base = cg.baseline(ctx)
    print(f"baseline reproduced {base['baseline_nm']:.9f} in {time.time() - t0:.0f}s", flush=True)
    decode_meta = json.loads((OUT / "olmo2_native24_decode_meta.json").read_text())
    decoded = {d["signal"]: d for d in decode_meta["decoded"]}

    guards, reports = {}, {}
    for name in NAMES:
        sig = np.load(OUT / f"{name}_oof.npy")
        g = cg.guarded_accept(sig, name, ctx, base)
        guards[name] = g
        report = {
            "baseline_nm": base["baseline_nm"],
            "reference": cg.REF,
            "distinct": base["distinct"],
            "per_fold": base["folds"],
            "guard": g,
        }
        atomic_json(OUT / f"canonical_gate_{name}.json", report)
        reports[name] = report
        print(
            f"{name:20} outer0={g['outer0']:.6f} corr={g['corr']:.6f} "
            f"gate={g['gate']:.9f} gain={g['gain']:+.9f} "
            f"F1/F2/F3={g['F1']}/{g['F2']}/{g['F3']} "
            f"PASS={g['all_guards_pass']} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    meta = {
        "task": "olmo2_native24 small-file OOF mining",
        "date": "2026-12-01",
        "baseline_ref": cg.REF,
        "baseline_reproduced": base["baseline_nm"],
        "clean_ref_outer0": cg.CLEAN_REF_OUTER0,
        "guard_rules": {"F1": "outer0 < 0.75", "F2": "corr < 0.88", "F3": "gain > +0.005"},
        "dataset": "lightningv08/ntl-olmo2-native24-final-inference-assets (1058 files, 6 pages)",
        "results": [
            {
                **decoded[n],
                "guard": guards[n],
                "meta_file": f"assets/outputs/canonical_gate_{n}.json",
            }
            for n in NAMES
        ],
        "not_decoded": decode_meta["not_decoded"],
        "accepted": [n for n in NAMES if guards[n]["all_guards_pass"]],
        "verdict": (
            "PASS: " + ", ".join(n for n in NAMES if guards[n]["all_guards_pass"])
            if any(guards[n]["all_guards_pass"] for n in NAMES)
            else "NO SIGNAL PASSES F1/F2/F3; no promotion, no submission."
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(OUT / "olmo2_native24_mining_meta.json", meta)
    print(meta["verdict"], flush=True)


if __name__ == "__main__":
    main()
