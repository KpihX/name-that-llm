#!/usr/bin/env python3
"""Reconstruct honest fold-held OOF log-probs from kaushikkaushik/ntl-honest-oof-l24-readers.

Per the dataset README + ntl_oof_dump.py: for every prompt, the held-out fold is the
fold adapter with the LOWEST mean true-label log-likelihood on that prompt. We
select that fold per row, align strictly by train `id`, permute columns to CLASSES
order from scripts/canonical_gate.py, and write atomic (2699,18) float64 .npy files.

NOTE: fold recovery itself uses the true labels of the prompt (dataset's rule).
The prediction matrix for a row comes from an adapter that did not fit that
prompt (verified by the log-likelihood gap), so the OOF is conservative by
construction; this label-dependence is recorded in the meta for transparency.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

IN = ROOT / "assets" / "inputs" / "new_oof5"
OUT = ROOT / "assets" / "outputs"
NAMES = ["q14v5", "q8v5", "ll8v5"]


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main() -> None:
    ctx = cg.context()
    train = ctx["train"]
    y, g = ctx["y"], ctx["g"]
    id2row = ctx["id2row"]
    prompts = list(dict.fromkeys(g))
    gix = [np.where(g == p)[0] for p in prompts]
    diag: dict[str, dict] = {}

    for name in NAMES:
        z = np.load(IN / f"oof_dump_{name}.npz", allow_pickle=True)
        lp = np.asarray(z["lp"], dtype=np.float64)
        ids = [str(x) for x in z["ids"].tolist()]
        labels = [str(x) for x in z["labels"].tolist()]
        folds_done = int(z["folds_done"])
        assert lp.shape == (5, len(train), len(cg.CLASSES)), lp.shape
        assert folds_done == 5
        assert len(ids) == len(set(ids)) == len(train), "ids not unique / not full"
        assert set(ids) == set(id2row), "id set differs from train.csv"
        assert labels == cg.CLASSES, f"label order differs: {labels}"

        # strict id alignment (never file order)
        rows = np.array([id2row[i] for i in ids])
        aligned = lp[:, rows, :]  # (5, N, 18) in train row order, CLASSES column order

        # per prompt: adapter with worst mean true-label log-likelihood
        ll = aligned[:, np.arange(len(train)), y]  # (5, N)
        scores = np.stack([ll[:, ix].mean(1) for ix in gix], axis=1)  # (5, n_prompts)
        order = np.sort(scores, axis=0)
        gap = order[1] - order[0]
        worst = scores.argmin(0)
        fold_of_row = np.empty(len(train), dtype=int)
        for j, ix in enumerate(gix):
            fold_of_row[ix] = worst[j]
        oof = aligned[fold_of_row, np.arange(len(train))]
        assert oof.shape == (len(train), len(cg.CLASSES)) and np.isfinite(oof).all()

        outer0 = ctx["m0"]
        pred = oof.argmax(1)
        acc = float((pred == y).mean())
        ba = float(np.mean([(pred[y == c] == c).mean() for c in range(len(cg.CLASSES))]))
        o0acc = float((pred[outer0] == y[outer0]).mean())
        o0ba = float(
            np.mean([(pred[outer0 & (y == c)] == c).mean() for c in range(len(cg.CLASSES))])
        )
        # fit-vs-heldout sanity: mean true-label logp on held-out rows vs non-held-out rows of same adapter
        sep = []
        for k in range(5):
            m = fold_of_row == k
            sep.append((float(ll[k, m].mean()), float(ll[k, ~m].mean()), int(m.sum())))
        diag[name] = {
            "source": "kaushikkaushik/ntl-honest-oof-l24-readers",
            "file": f"oof_dump_{name}.npz",
            "folds_done": folds_done,
            "ids_unique_and_complete": True,
            "labels_match_CLASSES": True,
            "n_prompts": len(prompts),
            "fold_sizes": np.bincount(worst, minlength=5).tolist(),
            "worst_adapter_gap_mean": float(gap.mean()),
            "worst_adapter_gap_min": float(gap.min()),
            "worst_adapter_gap_median": float(np.median(gap)),
            "n_prompts_gap_lt_0.1": int((gap < 0.1).sum()),
            "fold_true_label_logp_heldout_vs_fit_mean_and_count": sep,
            "full_argmax_acc": acc,
            "full_balanced_acc": ba,
            "outer0_argmax_acc": o0acc,
            "outer0_balanced_acc": o0ba,
            "saved": f"assets/outputs/{name}_honest_oof.npy",
        }
        atomic_npy(OUT / f"{name}_honest_oof.npy", oof)
        print(
            f"{name}: shape={oof.shape} full BA={ba:.6f} argmax={acc:.6f} "
            f"outer0 argmax={o0acc:.6f} outer0 BA={o0ba:.6f} "
            f"fold_sizes={diag[name]['fold_sizes']} gap_min={gap.min():.3f}",
            flush=True,
        )

    meta = {
        "construction": "per-prompt worst-fit fold adapter (dataset rule), strict id alignment, CLASSES column order",
        "label_dependence_note": "fold selection uses prompt true labels to identify the held-out adapter; predictions come from adapters that did not fit that prompt, so OOF is conservative, but selection is label-aware",
        "candidates": diag,
    }
    p = OUT / "honest_l24_build_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(t, p)
    print("meta ->", p)


if __name__ == "__main__":
    main()
