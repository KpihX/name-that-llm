#!/usr/bin/env python3
"""Append the 22:11Z decision-cycle verification checkpoint to docs/STATE.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "docs" / "STATE.md"
note = (
    "\n## 94. Decision-cycle verification — 2026-12-02T22:11Z\n\n"
    "Live `kaggle competitions submissions name-that-llm` (background job "
    "`sh_238cf9cb5001WX72Is0TRWvAij`, RC=0): ref `59268396` (v42, k2 CV 0.766704) "
    "still `SubmissionStatus.PENDING`, no publicScore. Scored rows remain v8 "
    "`58663934`=0.693 and `58659316`=0.694; v10 `58551925`=0.435. BASELINE stays "
    "the scored v8 row (cv 0.751648, LB 0.693, ref 58520656) — no promotion from "
    "PENDING. Live `scripts/lb_target.py` re-read at 2026-12-02T22:11:00Z: top1 "
    "0.820, top2 0.816, top3 0.813 (unchanged). Best verified k2 gate 0.766704 "
    "remains below Top-3; no final-tier gate qualifies. Window open to "
    "2026-12-03 07:45 CET. No push/submit this cycle.\n\n"
    "---\n\n"
)
p.write_text(p.read_text(encoding="utf-8") + note, encoding="utf-8")
print("APPENDED", len(note))
