#!/usr/bin/env python3
"""Pre-declared PB115 stack combinations with newly mined OOF signals.

The deployment-matched stack that produced v42 (CV 0.766704) is
``base12 + pb115`` with TS pinned at 0.45. This script adds one new signal at a
time to that stack and to two smaller pre-declared templates, scoring every
combination with the exact canonical cross-fitted ``gate_nm``. No weight or
template is selected using the outer0 guard rows.

Signals added here are the genuinely new artifacts mined this cycle:
the winter repo Q8 native warmstart logits/probs, GLM4-9B, Gemma4-12B and
Qwen3.5-9B OOFs, plus the locally cross-fitted nonlinear 14B readouts.

Examples:
    >>> TEMPLATES["v42"]["signals"][:2]
    ['pb115']
    >>> main()  # doctest: +SKIP
    writes assets/outputs/new_signal_combos_meta.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
WIN = ROOT / "assets" / "inputs" / "winter_checkpoints"

_spec = importlib.util.spec_from_file_location("signal_combo", ROOT / "tmp/250_signal_combo.py")
assert _spec and _spec.loader
_combo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_combo)
load_candidates = _combo.load_candidates
run_combo = _combo.run_combo

TEMPLATES = {
    "pb115_only": {"signals": ["pb115"]},
    "pb115_e2_p2x": {"signals": ["pb115", "e2", "p2x_g1"]},
    "pb115_lo_lg_e2_p2x": {"signals": ["pb115", "lo", "lg", "e2", "p2x_g1"]},
    "v42": {"signals": ["pb115"]},  # base12 is always present via cg.base_z()
}
FINAL_TIER_CV = 0.751648 + 0.025  # BASELINE CV + preflight default major-jump


def atomic_json(path: Path, obj: dict) -> None:
    """Write a JSON object atomically via a sibling temp file.

    Args:
        path: Destination ``.json`` path.
        obj: JSON-serialisable object.

    Returns:
        None.

    Examples:
        >>> atomic_json(Path('/tmp/x.json'), {'a': 1})  # doctest: +SKIP
        writes /tmp/x.json
    """
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def load_new() -> dict[str, np.ndarray]:
    """Load the newly mined signals as row-wise z-scored matrices.

    Returns:
        Dict mapping short names to z-scored (2699, 18) matrices. Missing
        files are skipped so the sweep always completes.

    Examples:
        >>> sorted(load_new().keys())[:2]  # doctest: +SKIP
        ['q8logits', 'q8probs']
    """
    spec = {
        "q8logits": WIN / "exp65d_native_q8_warmstart_v2/oof_logits_5fold.npy",
        "q8probs": WIN / "exp65d_native_q8_warmstart_v2/oof_probs_5fold.npy",
        "glm4": WIN / "exp57c_glm4_9b_v2_2xt4/oof_probs_5fold.npy",
        "gemma4": WIN / "exp60d_gemma4_12b_v2_colab_l4/oof_probs_5fold.npy",
        "qwen35": WIN / "exp61b_qwen35_9b_l4/oof_probs_5fold.npy",
        "e2lr": OUT / "lora14b_e2_lr_oof.npy",
        "e2rbf": OUT / "lora14b_e2_rbf_oof.npy",
    }
    out: dict[str, np.ndarray] = {}
    for name, path in spec.items():
        if not path.exists():
            continue
        a = np.asarray(np.load(path), dtype=float)
        if "probs" in name or name in ("glm4", "gemma4", "qwen35"):
            a = np.log(np.clip(a, 1e-12, 1))
        out[name] = cg.normz(a)
    return out


def main() -> None:
    """Score every pre-declared template with and without each new signal.

    Args:
        None.

    Returns:
        None; writes ``assets/outputs/new_signal_combos_meta.json``.
    """
    t0 = time.time()
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_candidates()
    new = load_new()
    print(f"new signals: {sorted(new)}", flush=True)
    report = {
        "protocol": "canonical cross-fitted gate_nm, TS pinned 0.45, 16 k=2 draws",
        "reference_gate": cg.REF,
        "ledger_v42_cv": 0.766704,
        "final_tier_cv_threshold": FINAL_TIER_CV,
        "new_signals": sorted(new),
        "templates": {k: v["signals"] for k, v in TEMPLATES.items()},
        "combos": {},
    }
    for key, tmpl in TEMPLATES.items():
        score, folds = run_combo(base, cands, tmpl["signals"])
        report["combos"][key] = {"signals": tmpl["signals"], "gate": score, "per_fold": folds}
        print(f"{key:24s} {score:.9f}", flush=True)
    for nname in sorted(new):
        cands[nname] = new[nname]
        for key, tmpl in TEMPLATES.items():
            names = tmpl["signals"] + [nname]
            score, folds = run_combo(base, cands, names)
            report["combos"][f"{key}+{nname}"] = {
                "signals": names, "gate": score, "per_fold": folds,
                "delta": score - report["combos"][key]["gate"],
            }
            print(f"{key + '+' + nname:24s} {score:.9f} (delta {score - report['combos'][key]['gate']:+.6f})", flush=True)
        del cands[nname]
    report["elapsed_s"] = time.time() - t0
    report["qualifying_final"] = [
        k for k, v in report["combos"].items() if v["gate"] > FINAL_TIER_CV
    ]
    atomic_json(OUT / "new_signal_combos_meta.json", report)
    print(f"DONE {time.time() - t0:.1f}s qualifying_final={report['qualifying_final']}", flush=True)


if __name__ == "__main__":
    main()
