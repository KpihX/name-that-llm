#!/usr/bin/env python3
"""Print keyword-matching lines (with context) from selected kernel cells.

Usage: python 332.py <kernel-dir> <cell-idx> <cell-idx> ... -- <keyword> [keyword...]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
argv = sys.argv[1:]
sep = argv.index("--")
kernel = argv[0]
targets = [int(a) for a in argv[1:sep]]
kws = argv[sep + 1 :]
pat = re.compile("|".join(re.escape(k) for k in kws), re.I)

d = ROOT / "tmp" / "new_kernel_wave" / kernel
nb = json.loads(next(d.glob("*.ipynb")).read_text())
cells = nb.get("cells", [])
for i in targets:
    s = cells[i].get("source", "")
    s = "".join(s) if isinstance(s, list) else s
    lines = s.splitlines()
    hits = [j for j, ln in enumerate(lines) if pat.search(ln)]
    print(f"\n{'='*100}\n### CELL[{i}] len={len(s)} hits={len(hits)} / {len(lines)} lines")
    shown: set[int] = set()
    for j in hits:
        for k in range(max(0, j - 2), min(len(lines), j + 3)):
            if k not in shown:
                shown.add(k)
                print(f"{k+1:4d}: {lines[k]}")
        print("    ...")
