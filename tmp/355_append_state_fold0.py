#!/usr/bin/env python3
"""Append the Qwen3Emb fold0 diagnostic verdict to docs/STATE.md (append-only)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "docs" / "STATE.md"
note = (
    "\n## 93. Qwen3Emb-0.6B fold0 diagnostic — too weak, not gateable "
    "(2026-12-02T23:10CET)\n\n"
    "Fetched `saumon:/tmp/ntl/ntl06b/diag_saumon/qwen3emb06b_oof_f0.npy` to "
    "`assets/outputs/qwen3emb06b_oof_f0.npy` (39008 B, shape (540,18), float32, "
    "all finite). Mandatory F1 guard: argmax accuracy on held-out fold0 (540 rows, "
    "utkarsh folds==0) = **0.168519**. F1 passes (< 0.75, no contamination) but the "
    "signal is FAR BELOW the clean reference 0.4838 (exp62) — this is a "
    "`diag_saumon` diagnostic/undertrained artifact, NOT a trained fold-held backbone. "
    "Not gateable; do not assemble into a finalizer or treat as a result. The "
    "`qwen3emb06b_meta.json` finalizer remains a scaffold (5/5 folds absent).\n\n"
    "---\n\n"
)
p.write_text(p.read_text(encoding="utf-8") + note, encoding="utf-8")
print("APPENDED", len(note))
