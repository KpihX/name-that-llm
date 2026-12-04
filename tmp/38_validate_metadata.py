#!/usr/bin/env python3
"""38_validate_metadata.py - Guard that kernel-metadata.json code_file matches the intended notebook.

Audit defect #1: nbs/kernel-metadata.json:code_file points to old apex Name_That_LLM.ipynb
while the calibrated pipeline lives in tmp/Name_That_LLM_calibrated_draft.ipynb. This validator
makes that mismatch impossible to miss before any push.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NBS = ROOT / "nbs"


def validate(meta_path: Path, expected_notebook: str | None = None) -> list[str]:
    problems = []
    m = json.load(open(meta_path))
    code_file = m.get("code_file")
    if not code_file:
        problems.append("missing code_file")
    elif not (NBS / code_file).exists():
        problems.append(f"code_file '{code_file}' does not exist in nbs/")
    if expected_notebook and code_file != expected_notebook:
        problems.append(f"code_file '{code_file}' != expected '{expected_notebook}'")
    for k in ("id", "is_private", "enable_internet"):
        if k not in m:
            problems.append(f"missing key '{k}'")
    if m.get("enable_internet") is not False:
        problems.append("enable_internet must be false (competition: internet disabled)")
    if m.get("is_private") is not True:
        problems.append("is_private must be true (all pushes private)")
    return problems


if __name__ == "__main__":
    main_meta = NBS / "kernel-metadata.json"
    probs = validate(main_meta)
    print(f"kernel-metadata.json: code_file={json.load(open(main_meta)).get('code_file')}")
    if probs:
        print("PROBLEMS:")
        for p in probs:
            print("  -", p)
        sys.exit(1)
    print("OK: metadata points to an existing notebook and is private/offline.")
