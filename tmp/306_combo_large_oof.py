#!/usr/bin/env python3
"""Pre-declared PB115 combinations for the decoded large-OOF candidates.

Only candidates that pass F1 (outer0 < 0.75) and F2 (corr < 0.88) are combined.
The three combination templates are fixed in advance and mirror the §39 combos:

  pb115+<cand>                          (minimal)
  pb115+e2+p2x_g1+<cand>                (all provenance-confirmed)
  pb115+lo+lg+e2+p2x_g1+<cand>          (ledger BASELINE config)

No weight or template is chosen using the outer0 guard set; all numbers are
scored with the canonical cross-fitted ``cg.gate_nm`` (TS pinned 0.45).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tmp"))
# tmp/250_signal_combo.py starts with a digit, so load it by path.
import importlib.util  # noqa: E402

import canonical_gate as cg  # noqa: E402

_spec = importlib.util.spec_from_file_location("signal_combo", ROOT / "tmp/250_signal_combo.py")
assert _spec and _spec.loader
_signal_combo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_signal_combo)
load_candidates = _signal_combo.load_candidates
run_combo = _signal_combo.run_combo

OUT = ROOT / "assets" / "outputs"
TEMPLATES = {
    "pb115_only": ["pb115"],
    "pb115_e2_p2x": ["pb115", "e2", "p2x_g1"],
    "pb115_lo_lg_e2_p2x": ["pb115", "lo", "lg", "e2", "p2x_g1"],
}


def atomic_json(path: Path, obj: dict) -> None:
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def main() -> None:
    t0 = time.time()
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_candidates()
    decode = json.loads((OUT / "large_oof_decode_meta.json").read_text())
    names = [d["signal"] for d in decode["decoded"]]
    eligible: list[str] = []
    for name in names:
        g = json.loads((OUT / f"canonical_gate_{name}.json").read_text())["guard"]
        if g["F1"] and g["F2"]:
            eligible.append(name)
            cands[name] = cg.normz(np.load(OUT / f"{name}_oof.npy"))
    print(f"eligible={len(eligible)}/{len(names)}", flush=True)

    report = {
        "task": "pre-declared PB115 combos with large-OOF candidates",
        "protocol": "canonical cross-fitted gate_nm, TS pinned 0.45, no outer0 tuning",
        "reference_gate": cg.REF,
        "ledger_baseline_cv": 0.766704,
        "templates": TEMPLATES,
        "eligible": eligible,
        "ineligible": [n for n in names if n not in eligible],
        "combos": {},
    }
    for label, combo in TEMPLATES.items():
        score, folds = run_combo(base, cands, combo)
        report["combos"][label] = {"signals": combo, "gate": score, "per_fold": folds}
        print(f"{label:24s} gate={score:.9f}", flush=True)

    for name in eligible:
        for label, combo in TEMPLATES.items():
            key = f"{label}+{name}"
            score, folds = run_combo(base, cands, combo + [name])
            report["combos"][key] = {
                "signals": combo + [name],
                "gate": score,
                "gain_vs_template": score - report["combos"][label]["gate"],
                "gain_vs_ref": score - cg.REF,
                "beats_ledger_baseline": bool(score > 0.766704),
                "per_fold": folds,
            }
            print(
                f"{key:48s} gate={score:.9f} d={score - report['combos'][label]['gate']:+.9f} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(OUT / "large_oof_combo_meta.json", report)
    print(f"saved {OUT / 'large_oof_combo_meta.json'}", flush=True)


if __name__ == "__main__":
    main()
