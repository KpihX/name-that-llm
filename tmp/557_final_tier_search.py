#!/usr/bin/env python3
"""Pre-declared search for a FINAL-tier major-jump candidate.

BASELINE CV = 0.751648; final-tier major-jump needs >= 0.776648. v49 gate =
0.770988, short by 0.00566. This searches combinations of deployable guard-
passing OOFs (incl. v49's bias-folded GLM and 27B centered head) via gate_nm
to see if any reaches the threshold. Research: deployability of each feature
must still be checked before any submission.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/557_final_tier_search.py  # doctest: +SKIP
"""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
THRESH = 0.751648 + 0.025


def main() -> None:
    """Search deployable combos for final-tier threshold.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    core = {
        "FAM": "famspec_center_k100_oof.npy",
        "GLMb": "glm_folded_bias_oof.npy",
        "LDA": "482_cent_lda_oof.npy",
        "HGB": "hgb_l31_oof.npy",
        "M32": "433_mlp32_oof.npy",
        "M64": "433_mlp64_oof.npy",
        "Q27": "q27b_p2x_centered_group_oof.npy",
        "G9": "glm9b_p4_centered_group_oof.npy",
        "E2": "432_hgb_l31_ck150_oof.npy",
    }
    sigs: dict[str, np.ndarray] = {}
    for k, fn in core.items():
        p = OUT / fn
        if not p.exists():
            print(f"MISSING {k}: {fn}", flush=True)
            continue
        a = np.load(p)
        if a.shape == (ctx["N"], cg.K) and np.isfinite(a).all():
            sigs[k] = cg.normz(a)
    print(f"available {sorted(sigs)}; threshold {THRESH:.6f}", flush=True)
    results: list[tuple[float, tuple[str, ...]]] = []
    for r in (2, 3):
        for combo in itertools.combinations(sorted(sigs), r):
            if "FAM" not in combo or "GLMb" not in combo:
                continue
            trial = dict(base["signals"])
            for k in combo:
                trial[k] = sigs[k]
            gate, _ = cg.gate_nm(trial, ctx)
            results.append((float(gate), combo))
    results.sort(reverse=True)
    for gate, combo in results[:15]:
        print(f"{'+'.join(combo):24s} gate={gate:.6f} vs_thresh={gate - THRESH:+.6f}", flush=True)
    report = {"threshold": THRESH, "v49": 0.770988,
              "top": [{"combo": list(c), "gate": g} for g, c in results[:20]],
              "any_final_tier": any(g >= THRESH for g, _ in results)}
    p = OUT / "final_tier_search_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)
    print(f"any_final_tier={report['any_final_tier']}", flush=True)


if __name__ == "__main__":
    main()
