#!/usr/bin/env python3
"""240 - Reproduce the Llama-8B fold-held F1/F2 prefilter (see docs/llama8b_audit.md)."""

# The authoritative run was executed inline on 2026-11-21; this stub records the
# exact protocol and points to the persisted meta. Numbers: llama8b_prefilter_meta.json.
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets/outputs"
m = json.load(open(OUT / "llama8b_prefilter_meta.json"))
print("protocol:", m["protocol"])
for n, r in m["candidates"].items():
    print(
        f"{n:36s} F1={r['F1']} F2={r['F2']} outer0={r['outer0']:.4f} corr={r['corr']:+.4f} survivor={r['survivor']}"
    )
print("survivors:", m["survivors"])
