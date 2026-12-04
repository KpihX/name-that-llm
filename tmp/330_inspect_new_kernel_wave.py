#!/usr/bin/env python3
"""Light JSON inspection of the six pulled 2026-12-02 kernels (no compute)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp" / "new_kernel_wave"

KEY = re.compile(
    r"\b(oof|out.of.fold|fold.?held|readout|logit|prob|\.npy|\.npz|\.parquet|"
    r"hungarian|hung|distinct|decoder|argmax|sinkhorn|centroid|center|"
    r"dataset|model|classes|LABELS|CLASSES|oof_ba|balanced.accuracy|"
    r"hgb|lightgbm|lgbm|stylometr|boundary|collision|queue|ramp|glm|"
    r"cross.?valid|GroupKFold|prompt.?group|validation)\b",
    re.I,
)


def cells_of(nb: dict) -> list:
    return nb.get("cells", [])


def text_of(c: dict) -> str:
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


for d in sorted(BASE.iterdir()):
    if not d.is_dir():
        continue
    nbs = list(d.glob("*.ipynb"))
    if not nbs:
        continue
    nb = json.loads(nbs[0].read_text())
    meta = json.loads((d / "kernel-metadata.json").read_text())
    cells = cells_of(nb)
    print("=" * 100)
    print(f"KERNEL {d.name}  file={nbs[0].name}  n_cells={len(cells)}")
    print(
        "META title=",
        meta.get("title"),
        "| id=",
        meta.get("id"),
        "| dataset_sources=",
        meta.get("dataset_sources"),
        "| model_sources=",
        meta.get("model_sources"),
        "| code_file=",
        meta.get("code_file"),
    )
    for i, c in enumerate(cells):
        t = text_of(c)
        ct = c.get("cell_type", "?")
        first = " ".join(t.split())[:180]
        hit = "KEY" if KEY.search(t) else ""
        print(f"  [{i:02d}] {ct:9s} len={len(t):7d} {hit:3s} :: {first}")
