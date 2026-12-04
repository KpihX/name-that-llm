#!/usr/bin/env python3
"""Pre-declared combinations of the GLM-marginal delta with the §39 PB115 stack.

Every variant here was already accepted by the F1/F2/F3 guard
(``assets/outputs/canonical_gate_glm_marginal_<alpha>.json``). Combinations are
fixed in advance — no outer0 tuning, no weight fitting outside the canonical
``canonical_gate.gate_nm`` cross-fit.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/312_glm_marginal_combos.py \
        --out assets/outputs/glm_marginal_combo_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

# tmp/250_signal_combo.py starts with a digit, so load it by path.
_spec = importlib.util.spec_from_file_location(
    "signal_combo_250", ROOT / "tmp" / "250_signal_combo.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
load_candidates = _mod.load_candidates

OUT = ROOT / "assets" / "outputs"
ALPHAS = ("0.00", "0.30", "0.50", "0.60")
TARGET = 0.768610197667  # §39 best in-fold linear PB115 combo, pre-declared bar

# Fixed templates; "glm" is replaced by one pre-declared alpha at a time.
TEMPLATES = {
    "pb115+glm": ["pb115", "glm"],
    "pb115+e2+glm": ["pb115", "e2", "glm"],
    "pb115+e2+p2x_g1+glm": ["pb115", "e2", "p2x_g1", "glm"],
    "pb115+e2+p2x_g1+q8n+glm": ["pb115", "e2", "p2x_g1", "q8n_plain", "glm"],
    "pb115+lo+lg+e2+p2x_g1+glm": ["pb115", "lo", "lg", "e2", "p2x_g1", "glm"],
    "pb115+lo+lg+e2+p2x_g1+q8n+glm": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"],
}


def run_combo(base: dict[str, np.ndarray], cands: dict[str, np.ndarray], names: list[str]):
    """Score one pre-declared combination with the canonical cross-fitted gate."""
    z = dict(base)
    for name in names:
        z[name] = cands[name]
    return cg.gate_nm(z, cg.context())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "glm_marginal_combo_meta.json")
    args = ap.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_candidates()
    report = {
        "target_section39_best": TARGET,
        "canonical_ref": cg.REF,
        "combos": {},
    }
    for alpha in ALPHAS:
        cands["glm"] = cg.normz(np.load(OUT / f"glm_marginal_{alpha}_oof.npy"))
        for label, names in TEMPLATES.items():
            score, folds = run_combo(base, cands, names)
            key = f"alpha{alpha}__{label}"
            report["combos"][key] = {
                "alpha": alpha,
                "signals": names,
                "gate": score,
                "gain_vs_section39": score - TARGET,
                "beats_section39": bool(score > TARGET),
                "per_fold": folds,
            }
            print(
                f"{key:46s} gate={score:.9f} gain={score - TARGET:+.9f} beats={score > TARGET}",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"meta -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
