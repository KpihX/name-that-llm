"""Dump chosen full cell sources from the pulled kernel for close reading."""
import json
import pathlib
import sys

p = pathlib.Path(__file__).parent / "0-730-glm-queue-ramp-curly-free-glm-queue.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))
cells = nb["cells"]
wanted = [int(x) for x in sys.argv[1:]]
for i in wanted:
    src = "".join(cells[i].get("source", []))
    print(f"\n{'=' * 30} CELL {i} ({cells[i]['cell_type']}, {len(src)} chars) {'=' * 30}\n")
    print(src)
