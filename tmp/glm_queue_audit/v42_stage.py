"""Inspect v42 notebook for GLM likelihood stage / coverage-cap flags (light JSON only)."""
import json
import pathlib
import re

p = pathlib.Path('/home/kpihx/Labs/Pro/Kaggle/name-that-llm/nbs/Name_That_LLM_v42_segfix.ipynb')
nb = json.loads(p.read_text(encoding='utf-8'))
pat = re.compile(r'V1_COST|max.?cover|hybrid.?alpha|n_sel|coverage|deadline|V1_DEADLINE|v1_stage|--w-override|pb115|prefix-votes', re.I)
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    hits = [(j, ln) for j, ln in enumerate(src.splitlines(), 1) if pat.search(ln)]
    if not hits:
        continue
    print(f"\n-- cell {i} ({c['cell_type']}, {len(src)} chars), {len(hits)} hits")
    for j, ln in hits[:40]:
        s = ln.strip()
        print(f"   L{j}: {s[:240]}")
