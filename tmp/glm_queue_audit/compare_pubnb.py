"""Light local comparison: extract mechanism-bearing lines from pulled public notebooks."""
import json
import pathlib
import re

base = pathlib.Path('/home/kpihx/Labs/Pro/Kaggle/name-that-llm')
paths = [
    'tmp/glm_queue_audit/0-730-glm-queue-ramp-curly-free-glm-queue.ipynb',
    'tmp/pubnb_alexchilton_moved/name-that-llm-0-730-what-moved-the-board.ipynb',
    'tmp/pubnb_areebbb_lineup/0-729-the-model-lineup.ipynb',
    'tmp/pubnb_goodpjw_ablate/name-that-llm-paired-lb-ablations-lb-0-730.ipynb',
    'tmp/pubnb_lightningv08_glm54/0-730-qwen3-8-27b-pb115-54-feature-glm-vote.ipynb',
    'tmp/pubnb_ozertuu_gate/0-730-residual-sibling-gating-pb115-hybrid.ipynb',
    'nbs/Name_That_LLM_v42_segfix.ipynb',
]
pat = re.compile(r'curly|ramp|hybrid.?alpha|marginal_logodds|queue_policy|max_cover|def compute_hybrid_delta|positions\[order\]|fraction\s*=|evidence_delta', re.I)
for rel in paths:
    p = base / rel
    nb = json.loads(p.read_text(encoding='utf-8'))
    print(f"\n{'=' * 20} {rel} ({p.stat().st_size} B, {len(nb['cells'])} cells) {'=' * 20}")
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', []))
        hits = [(j, ln) for j, ln in enumerate(src.splitlines(), 1) if pat.search(ln)]
        if not hits:
            continue
        print(f"  -- cell {i} ({c['cell_type']}, {len(src)} chars): {len(hits)} hits")
        for j, ln in hits:
            s = ln.strip()
            if len(s) > 220:
                s = s[:220] + '…'
            print(f"     L{j}: {s}")
