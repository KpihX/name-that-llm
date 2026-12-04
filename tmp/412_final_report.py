#!/usr/bin/env python3
"""Final honest report: per-class OOF deltas, confound record, gate summary.

Purpose
-------
Reads the assembled (2699, 18) OOF matrices of the novel-pool arm, the
pre-declared row-count-matched old-pool control, and the post-caveat
class-stratified control.  Computes per-class and per-family OOF argmax
accuracies and their deltas, attaches the canonical gate/stability outcomes,
and records the class-mix confound explicitly.  Local light CPU only.

Args
----
--novel / --ctrl / --strat: OOF npy paths (strat optional).
--build-meta / --strat-meta: pool construction metas.
--gate-name-novel / --gate-name-ctrl / --gate-name-strat: gate JSON base names.
--out: atomic final report JSON under assets/outputs.

Return
------
0 on success; prints the JSON report.

Examples::

    .venv/bin/python tmp/412_final_report.py \\
      --novel assets/outputs/novelpool_modernbert_oof.npy \\
      --ctrl assets/outputs/ctrlpool_modernbert_oof.npy \\
      --strat assets/outputs/stratctrl_modernbert_oof.npy

    >>> family('gpt-5.6-sol'), family('glm-5.3-flash')
    ('gpt', 'glm')
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
CLASSES = cg.CLASSES


def family(name: str) -> str:
    """Canonical class -> coarse family for confound diagnostics."""
    if name.startswith("claude"):
        return "claude"
    if name.startswith("gemini"):
        return "gemini"
    if name.startswith("gpt"):
        return "gpt"
    if name.startswith("glm"):
        return "glm"
    if name.startswith("qwen"):
        return "qwen"
    return "kimi"


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomic JSON write via ``*.tmp`` then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def per_class(path: Path, y: np.ndarray) -> dict[str, Any]:
    """Load one OOF matrix and compute class/family argmax accuracies."""
    arr = np.asarray(np.load(path), dtype=float)
    if arr.shape != (len(y), len(CLASSES)) or not np.isfinite(arr).all():
        raise ValueError(f"{path}: bad matrix {arr.shape}")
    pred = arr.argmax(1)
    by_class = {c: float((pred[y == i] == i).mean()) if (y == i).any() else None
                for i, c in enumerate(CLASSES)}
    fam = np.array([family(c) for c in CLASSES])
    by_family = {f: float((pred[np.isin(y, np.where(fam == f)[0])] ==
                           y[np.isin(y, np.where(fam == f)[0])]).mean())
                 for f in sorted(set(fam.tolist()))}
    return {"path": str(path), "plain_ba": float((pred == y).mean()),
            "by_class": by_class, "by_family": by_family}


def deltas(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Element-wise a-b deltas for accuracy dictionaries (None-safe)."""
    out: dict[str, Any] = {}
    for key in ("plain_ba", "by_class", "by_family"):
        if key == "plain_ba":
            out[key] = float(a[key] - b[key])
        else:
            out[key] = {k: (None if a[key][k] is None or b[key][k] is None
                            else float(a[key][k] - b[key][k]))
                        for k in a[key]}
    return out


def load_json(path: Path) -> dict[str, Any] | None:
    """Return JSON dict or None when the arm was not run."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main(argv: list[str] | None = None) -> int:
    """CLI: assemble and atomically persist the honest final report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--novel", type=Path, default=OUT / "novelpool_modernbert_oof.npy")
    ap.add_argument("--ctrl", type=Path, default=OUT / "ctrlpool_modernbert_oof.npy")
    ap.add_argument("--strat", type=Path, default=OUT / "stratctrl_modernbert_oof.npy")
    ap.add_argument("--build-meta", type=Path, default=OUT / "novelpool_build_meta.json")
    ap.add_argument("--strat-meta", type=Path, default=OUT / "strat_control_build_meta.json")
    ap.add_argument("--out", type=Path, default=OUT / "novelpool_confound_report.json")
    args = ap.parse_args(argv)

    ctx = cg.context()
    y = ctx["y"]
    mats = {"novel": per_class(args.novel, y), "ctrl": per_class(args.ctrl, y)}
    if args.strat.exists():
        mats["strat"] = per_class(args.strat, y)
    report: dict[str, Any] = {
        "purpose": "novel-pool ModernBERT-large fold-held OOF: honest gate + confound audit",
        "reference_gate": cg.REF,
        "reference_gate_reproduced": bool(
            abs(cg.baseline(ctx)["baseline_nm"] - cg.REF) < 1e-9
        ),
        "matrices": mats,
        "deltas_novel_minus_ctrl": deltas(mats["novel"], mats["ctrl"]),
        "class_mix_confound": {
            "declared": True,
            "statement": (
                "The pre-declared ctrlmbert control matched the novel pool's ROW COUNT "
                "(103,369) but NOT its class mix: novel is heavily skewed "
                "(qwen3.8-max 346, gemini-3.6-flash 784, kimi-k3 772, gpt-5.5 951, "
                "glm-5.3 2308) whereas the old pool has a very different mix "
                "(qwen3.8-max 2,099, gemini-3.8-flash 10,624). Any novel-vs-ctrl delta "
                "is confounded by class composition and within-class sampling, not "
                "purely novelty."
            ),
            "mitigation": (
                "exp248/333 cap=2000/class makes the effective FIT-TIME per-class counts "
                "identical (2000) for all large classes, so the confound is much smaller "
                "than raw pool histograms suggest; a secondary post-caveat "
                "class-stratified control (seed 42, tag stratctrl) was added and the "
                "per-class/per-family OOF deltas are reported above."
            ),
            "build_meta": load_json(args.build_meta),
            "strat_build_meta": load_json(args.strat_meta),
        },
        "gates": {
            name: load_json(OUT / f"canonical_gate_{name}.json")
            for name in ("novelmbert", "ctrlmbert", "stratctrl")
        },
        "stability": {
            name: load_json(OUT / f"{name}_stability_meta.json")
            for name in ("novelmbert", "ctrlmbert", "stratctrl")
        },
    }
    if "strat" in mats:
        report["deltas_novel_minus_strat"] = deltas(mats["novel"], mats["strat"])
        report["deltas_ctrl_minus_strat"] = deltas(mats["ctrl"], mats["strat"])
    novel_gate = report["gates"]["novelmbert"]
    guard = novel_gate["guard"] if novel_gate else None
    report["honest_verdict"] = {
        "novel_guard_pass": bool(guard and guard["all_guards_pass"]),
        "novel_gain": float(guard["gain"]) if guard else None,
        "caveat": ("Confounded control; require the stratified arm and stability "
                   "before any promotion claim."),
        "promotion": "NONE -- research artifact only; no notebook/Kaggle write",
    }
    atomic_json(args.out, report)
    print(json.dumps({
        "out": str(args.out),
        "plain_ba": {k: v["plain_ba"] for k, v in mats.items()},
        "delta_novel_minus_ctrl": report["deltas_novel_minus_ctrl"]["plain_ba"],
        "delta_novel_minus_strat": (report["deltas_novel_minus_strat"]["plain_ba"]
                                    if "strat" in mats else None),
        "guard": guard,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
