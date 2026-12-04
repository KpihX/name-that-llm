#!/usr/bin/env python3
"""Append breadth-first lotte dispatch + LB re-read checkpoint to docs/STATE.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "docs" / "STATE.md"
note = (
    "\n## 100. Breadth-first dispatch on lotte + LB re-read (2026-12-02T23:48CET)\n\n"
    "Live `scripts/lb_target.py` re-read at 2026-12-02T22:48:10Z: top1 0.820, "
    "top2 0.816, top3 0.813 (unchanged). Live `kaggle competitions submissions`: "
    "ref 59268396 STILL SubmissionStatus.PENDING, no publicScore — BASELINE stays "
    "scored v8 (0.751648, LB 0.693, ref 58520656).\n\n"
    "Idle prepared hosts: requin (venv broken 2.7G, numpy missing — do not use), "
    "lotte (venv+data OK, script absent). Copied the 20K fold-held script "
    "requin->lotte; numpy/torch/transformers import OK. Dispatched a genuinely new "
    "family `microsoft/deberta-v3-base` on lotte fold-2 (cap 2000, 1 epoch, "
    "HF_HOME=/tmp/ntl/hf). First two attempts failed on missing tokenizer deps "
    "(no pip/uv in venv): copied tiktoken+sentencepiece from murene via orchestration "
    "pipe; import verified (sentencepiece needs libgomp but tokenizer uses tiktoken). "
    "Re-dispatched PID 83226. Two primary fold-0 pilots remain live: DeBERTa roussette "
    "PID 126845, RoBERTa-large murene PID 100225; watcher PID 1081444 copies the "
    "correct OOF names. No push, no submit, no question tool.\n\n"
    "---\n\n"
)
p.write_text(p.read_text(encoding="utf-8") + note, encoding="utf-8")
print("APPENDED", len(note))
