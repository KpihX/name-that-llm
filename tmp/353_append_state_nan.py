#!/usr/bin/env python3
"""Append the DeBERTa all-NaN rejection checkpoint to docs/STATE.md (append-only)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "docs" / "STATE.md"
note = (
    "\n## 92. DeBERTa full-pool OOF is all-NaN — definitive rejection "
    "(2026-12-02T22:03CET)\n\n"
    "`assets/outputs/fullpool_deberta_oof.npy` (388784 B, shape (2699,18)) was run "
    "through `scripts/canonical_gate.py --signal ... --name fullpool_deberta`: REJECTED "
    "with `expected finite (2699, 18) matrix, got (2699, 18)`. Direct numpy check: "
    "nan=48582, inf=0, rows_with_nan=2699 — i.e. EVERY element is NaN "
    "(2699*18=48582). The file is an all-NaN placeholder, not a trained OOF; "
    "F1/F2/F3 were never computed and no result exists. The accompanying "
    "`fullpool_deberta_meta.json` (`PARTIAL_NO_IMPUTATION`, guard null, 0 folds) is "
    "consistent with this: no fold ever landed. Do NOT treat this artifact as "
    "evidence of a backbone. Must re-extract real fold logits from "
    "roussette:/tmp/ntl/out/fullpool_deberta/ before any gate test.\n\n"
    "---\n\n"
)
p.write_text(p.read_text(encoding="utf-8") + note, encoding="utf-8")
print("APPENDED", len(note))
