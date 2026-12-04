#!/usr/bin/env python3
"""Print a line slice of a kernel cell. Usage: python 333.py <kernel> <cell> <start> <end>"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
kernel, ci, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
d = ROOT / "tmp" / "new_kernel_wave" / kernel
nb = json.loads(next(d.glob("*.ipynb")).read_text())
s = nb["cells"][ci].get("source", "")
s = "".join(s) if isinstance(s, list) else s
lines = s.splitlines()
for j in range(a - 1, min(b, len(lines))):
    print(f"{j+1:4d}: {lines[j]}")
