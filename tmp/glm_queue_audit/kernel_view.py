"""Light local inspection of the pulled 0.730 kernel notebook JSON (no network, no GPU)."""
import json
import pathlib

p = pathlib.Path(__file__).parent / "0-730-glm-queue-ramp-curly-free-glm-queue.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))
cells = nb["cells"]
print("nbformat", nb.get("nbformat"), "cells", len(cells), "bytes", p.stat().st_size)
for i, c in enumerate(cells):
    src = "".join(c.get("source", []))
    print(f"\n=== CELL {i} [{c['cell_type']}] chars={len(src)} ===")
    lines = src.splitlines()
    if c["cell_type"] == "markdown":
        print("\n".join(lines[:30]))
    else:
        # print first 40 lines and any lines with keywords of interest
        print("\n".join(lines[:40]))
        if len(lines) > 40:
            print(f"... ({len(lines) - 40} more lines)")
