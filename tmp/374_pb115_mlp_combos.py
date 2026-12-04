#!/usr/bin/env python3
"""Pre-declared combination test for the fold-held PB-115 MLP head (tmp/373).

The MLP alone passes F1/F2 but misses F3 (+0.004657). This script tests whether
it is nonetheless additive inside the standard PB-115 templates, using the
exact ``canonical_gate.gate_nm`` protocol and the candidate loader of
``tmp/250_signal_combo.py``. All templates are fixed here before scoring;
no weight tuning and no outer0 selection.

Examples::

    >>> import importlib.util, pathlib  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('x', 'tmp/374_pb115_mlp_combos.py')  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tmp"))
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402


def load_module(name: str, rel: str):
    """Import a numbered tmp script by file path.

    Args:
        name: module name to register.
        rel: path relative to the project root.

    Returns:
        Imported module object.

    Examples::

        >>> m = load_module('c250', 'tmp/250_signal_combo.py')  # doctest: +SKIP
        >>> callable(m.run_combo)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise ImportError(rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TEMPLATES = {
    "T1_pb115": ["pb115"],
    "T2_pb115_e2": ["pb115", "e2"],
    "T3_pb115_e2_p2x": ["pb115", "e2", "p2x_g1"],
    "T4_full": ["pb115", "lo", "lg", "e2", "p2x_g1"],
    "T5_full_q8n": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
}
BAR = 0.768610197667030


def main() -> None:
    """Score each template with and without the MLP head and persist results.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    c250 = load_module("c250", "tmp/250_signal_combo.py")
    cands = c250.load_candidates()
    a = np.load(ROOT / "assets" / "outputs" / "pb115_mlp_oof.npy")
    cands["mlp"] = cg.normz(a)
    base = cg.base_z()
    out = {}
    for tname, names in TEMPLATES.items():
        ref, _ = c250.run_combo(base, cands, names)
        test, _ = c250.run_combo(base, cands, names + ["mlp"])
        out[tname] = {"ref": ref, "with_mlp": test, "delta": test - ref, "beats_bar": test > BAR}
        print(f"{tname}: {ref:.9f} -> {test:.9f} (delta {test - ref:+.9f})", flush=True)
    dest = ROOT / "assets" / "outputs" / "pb115_mlp_combo_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps({"templates": out, "bar": BAR}, indent=2) + "\n")
    t.replace(dest)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
