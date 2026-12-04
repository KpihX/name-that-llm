#!/usr/bin/env python3
"""Consolidated audit of every new signal tested in this campaign window.

Reads only on-disk atomic meta artifacts; never invents a number. Produces a
single JSON report for the final wrap-up.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('a', 'tmp/390_final_audit.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"

GUARD_METAS = {
    "qwen3emb06b": "qwen3emb06b_oof_meta.json",
    "bge_base": "bge_base_oof_meta.json",
    "minilm": "minilm_assembly_meta.json",
    "famspec_center_k100": "famspec_centered_meta.json",
    "pb115_mlp": "pb115_mlp_meta.json",
    "hgb_l15": "canonical_gate_hgb_l15.json",
    "famspec": "canonical_gate_famspec.json",
    "lora14b_e2_lr": "canonical_gate_lora14b_e2_lr.json",
    "lora14b_e2_rbf": "canonical_gate_lora14b_e2_rbf.json",
}
STABILITY_METAS = {
    "qwen3emb06b": "qwen3emb06b_stability_meta.json",
    "bge_base": "bge_base_stability_meta.json",
    "minilm": "minilm_stability_meta.json",
    "famspec_center_k100": "famspec_center_k100_stability_meta.json",
    "famspec_center_k180": "famspec_center_k180_stability_meta.json",
    "hgb_l15": "hgb_l15_stability_meta.json",
    "famspec": "famspec_stability_meta.json",
    "pb115_mlp": "pb115_mlp_validate_meta.json",
}


def read(path: Path) -> dict[str, Any] | None:
    """Load a JSON meta if present.

    Args:
        path: JSON path.

    Returns:
        Parsed dict or None when absent.

    Examples::

        >>> read(Path('/definitely/absent')) is None
        True
    """
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Build and persist the consolidated audit report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    report: dict[str, Any] = {"guards": {}, "stability": {}, "submission": {}}
    for name, fn in GUARD_METAS.items():
        d = read(OUT / fn)
        if d is None:
            continue
        g = d.get("guard", d)
        if isinstance(g, dict) and "outer0" in g:
            report["guards"][name] = {
                k: g.get(k) for k in ("outer0", "corr", "gate", "gain", "all_guards_pass")
            }
    for name, fn in STABILITY_METAS.items():
        d = read(OUT / fn)
        if d is None:
            continue
        report["stability"][name] = {"winners": d.get("winners", [])}
    sub = read(OUT / "v43_submit_verified.json")
    score = read(OUT / "v43_lb_score.json")
    report["submission"] = {
        "ref": sub.get("ref") if sub else None,
        "status": sub.get("status") if sub else None,
        "lb_score": score.get("public_score") if score else None,
    }
    dest = OUT / "final_audit_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
