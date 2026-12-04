import json
import pathlib
import sys

p = pathlib.Path('/home/kpihx/Labs/Pro/Kaggle/name-that-llm/nbs/Name_That_LLM_v42_segfix.ipynb')
nb = json.loads(p.read_text(encoding='utf-8'))
for i in [int(x) for x in sys.argv[1:]]:
    src = ''.join(nb['cells'][i].get('source', []))
    print(f"\n===== v42 CELL {i} ({len(src)} chars) =====\n{src}\n")
