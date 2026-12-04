#!/usr/bin/env python3
"""Consolidate the honest L24 reader mining into a single auditable meta JSON."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
NAMES = ["q14v5", "q8v5", "ll8v5"]
MIRROR = ROOT / "assets" / "inputs" / "oof_mirror"


def main() -> None:
    ctx = cg.context()
    base_z = cg.base_z(ctx)
    built = json.loads((OUT / "honest_l24_build_meta.json").read_text(encoding="utf-8"))
    partners = {
        **base_z,
        "llama8b_centered_group": cg.normz(
            np.load(MIRROR / "assets__inputs__llama8b_centered_group_oof.npy")
        ),
        "llama8b_centered_loo": cg.normz(
            np.load(MIRROR / "assets__inputs__llama8b_centered_loo_oof.npy")
        ),
        "sw": cg.normz(np.load(MIRROR / "assets__outputs__sw_oof_logits.npy")),
        "TS": cg.normz(np.load(MIRROR / "assets__outputs__ts14b_oof_logits.npy")),
    }
    new_z = {n: cg.normz(np.load(OUT / f"{n}_honest_oof.npy")) for n in NAMES}

    candidates = {}
    for n in NAMES:
        g = json.loads((OUT / f"canonical_gate_{n}_honest.json").read_text(encoding="utf-8"))[
            "guard"
        ]
        candidates[n] = {
            "guard": g,
            "outer0_argmax_acc_direct": built["candidates"][n]["outer0_argmax_acc"],
            "outer0_balanced_acc_direct": built["candidates"][n]["outer0_balanced_acc"],
            "full_balanced_acc_direct": built["candidates"][n]["full_balanced_acc"],
            "fold_recovery": {
                "fold_sizes": built["candidates"][n]["fold_sizes"],
                "gap_min": built["candidates"][n]["worst_adapter_gap_min"],
                "gap_mean": built["candidates"][n]["worst_adapter_gap_mean"],
            },
            "corr_to_signals": {
                k: round(float(np.corrcoef(new_z[n].ravel(), v.ravel())[0, 1]), 4)
                for k, v in partners.items()
            },
            "verdict": "PASS_ALL_GUARDS" if g["all_guards_pass"] else "REJECT",
        }
    h3g = json.loads((OUT / "canonical_gate_honest_trio_h3.json").read_text(encoding="utf-8"))[
        "guard"
    ]
    meta = {
        "experiment": "honest_l24_mining",
        "dataset": "kaushikkaushik/ntl-honest-oof-l24-readers (Apache-2.0, 2.55 MB, downloaded to assets/inputs/new_oof5)",
        "construction": (
            "lp (5,2699,18) fold-adapter log-probs; per prompt select the fold with lowest mean "
            "true-label log-likelihood (dataset rule); strict id alignment; columns permuted to CLASSES order"
        ),
        "provenance_caveats": [
            "fold recovery uses each prompt's true labels to identify its held-out adapter; predictions come from an adapter that did not fit that prompt (gap >= 0.1 for all 150 prompts), so OOF is conservative but fold selection is label-aware",
            "adapters are from public dhruvtibarewal/nlm-l24-adapters-v5 (plain head); 30/30/30/30/30 prompts per revealed fold",
            "reader family overlaps base signals Q14/Q8/L3 already in the 12-signal gate",
        ],
        "baseline_nm": cg.REF,
        "candidates": candidates,
        "new_new_corr": {
            f"{a}_{b}": round(float(np.corrcoef(new_z[a].ravel(), new_z[b].ravel())[0, 1]), 4)
            for i, a in enumerate(NAMES)
            for b in NAMES[i + 1 :]
        },
        "supplementary_combo": {
            "name": "honest_trio_h3 (equal-weight z-scored mean of the three honest readers)",
            "guard": h3g,
            "verdict": "PASS_ALL_GUARDS" if h3g["all_guards_pass"] else "REJECT",
            "reason_run": "supplementary redundancy check; not required by the conditional combination step since no single candidate passed all guards",
        },
        "combination_step_with_oof_mirror": "NOT RUN: conditional step requires at least one of q14v5/q8v5/ll8v5 to pass all three guards; none did",
        "any_signal_passes_all_guards": any(
            c["guard"]["all_guards_pass"] for c in candidates.values()
        ),
        "gate_unchanged": True,
        "interpretation": (
            "All three reconstructed honest L24 readers are genuinely clean on the outer0 probe "
            "(argmax 0.6178-0.6494 vs clean reference 0.4838, well below the 0.75 contamination threshold) "
            "with perfectly balanced 30-prompt fold recovery and large worst-vs-second-worst gaps, so the "
            "dataset's fold-recovery rule appears to work and the earlier ll8v5 contamination verdict "
            "(outer0 0.820 for a different folded-adapter family) does not transfer to this plain-head dump. "
            "However, they are NOT new information for the gate: their flattened log-prob vectors correlate "
            "0.90-0.95 with the already-present Q14/Q8/L3 base signals (and 0.90-0.92 with the fixed 12-signal "
            "reference), so F2 fails for all three despite F1 passing. Cross-fitted F3 gains are only "
            "+0.0004 to +0.0019, far below +0.005, and the equal-weight trio (which is itself ~0.95 correlated "
            "across readers) gives a slightly negative gain (-0.0001). The genuine orthogonality is to the "
            "llama8b centered LOO/group signals (corr ~0.12) and TS14B (corr ~0.74), but those orthogonal "
            "directions are already represented in the base gate; adding a redundant L24 direction dilutes "
            "the pinned TS14B weight instead of helping. No Kaggle action."
        ),
    }
    p = OUT / "honest_l24_mining_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(t, p)
    print("meta ->", p)
    print("any pass:", meta["any_signal_passes_all_guards"])


if __name__ == "__main__":
    main()
