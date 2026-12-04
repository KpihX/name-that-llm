#!/usr/bin/env python3
"""Append the watcher-filename fix checkpoint to docs/STATE.md (append-only)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "docs" / "STATE.md"
note = (
    "\n## 99. Watcher filename fix + live pilots confirmed (2026-12-02T23:42CET)\n\n"
    "Root cause of stalled OOF waits: tmp/333 writes `mbert_large_oof_f{fold}.npy` "
    "(RoBERTa fold-0 -> `mbert_large_oof_f0.npy`), but the earlier watcher waited on "
    "`roberta_oof_f0.npy`. tmp/350 writes `fullpool_deberta_oof_f{fold}.npy`. No OOF "
    "file exists on either host yet. Killed old watcher PID 1055347; launched corrected "
    "`tmp/362_watch_live_pilots.sh` (PID 1081444, SYNTAX_OK) watching the exact remote "
    "names and copying to `assets/outputs/{fullpool_deberta,roberta}_oof_f0.npy`.\n\n"
    "Native-shell check confirmed: DeBERTa roussette PID 126845 52:10 elapsed 103% CPU "
    "15832 MiB; RoBERTa murene PID 100225 06:08 elapsed 100% CPU 8790 MiB; window open "
    "8.05 h to 2026-12-03 07:45 CET. Both fold-0 runs genuine, no result yet. No push, "
    "no submit, no question tool.\n\n"
    "---\n\n"
)
p.write_text(p.read_text(encoding="utf-8") + note, encoding="utf-8")
print("APPENDED", len(note))
