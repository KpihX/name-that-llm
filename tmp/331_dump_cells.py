#!/usr/bin/env python3
"""Dump full source of selected cells of a pulled kernel. Usage: python 331.py <dir> <i> [i...]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = ROOT / "tmp" / "new_kernel_wave" / sys.argv[1]
nb = json.loads(next(d.glob("*.ipynb")).read_text())
cells = nb.get("cells", [])
for a in sys.argv[2:]:
    i = int(a)
    c = cells[i]
    s = c.get("source", "")
    s = "".join(s) if isinstance(s, list) else s
    print(f"\n{'='*100}\n### CELL[{i}] {c.get('cell_type')} len={len(s)}\n{'='*100}")
    print(s)
