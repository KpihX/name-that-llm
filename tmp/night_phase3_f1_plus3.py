#!/usr/bin/env python3
"""Night phase 3a — F1-style check on the +3 delta signals (s421 / s434 / pb115).

Own implementation, CPU only, no repo script imported or executed, no Kaggle
call, no submission. Same method as phase 2 (tmp/night_phase2_f1.py):
for each signal, per-fold argmax accuracy on that signal's OWN OOF folds.
All three signals were built as OOF over the prompt-disjoint utkarsh folds
(folds.npy from the utkarsh two-stage dataset): each row was scored by a head
fitted on folds != f, so the per-fold accuracy is a genuine held-out check.

F1 (repo guard): a base signal fails iff its argmax accuracy on a
prompt-disjoint held-out outer fold is >= 0.75 (the cTS precedent:
outer0 0.8386 -> fail). The repo's own guard already recorded outer0 for
these three (canonical_gate_*.json): pb115 0.2635, 421_centered 0.2801,
434_centered 0.0779 — all F1 true. This script re-checks all 5 folds
independently, the same way phase 2 did for the 4 LoRA signals.

Inputs (all local, already in the clone / workspace):
- resources/name-that-llm/train.csv (labels, CLASSES order)
- resources/lora-heads/utkarsh-two-stage/folds.npy (utkarsh folds, 2699,)
- assets/outputs/421_centered_oof.npy, 434_centered_oof.npy,
  pb115_oof_logits.npy (log-probs/logits, CLASSES order, row-aligned to train)

Outputs: tmp/night_phase3_f1_plus3.json + stdout table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WS = Path.home() / "workspace" / "hackathon-llm"

CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
THRESH = 0.75

SIGNALS = {
    "s421": ROOT / "assets/outputs/421_centered_oof.npy",
    "s434": ROOT / "assets/outputs/434_centered_oof.npy",
    "pb115": ROOT / "assets/outputs/pb115_oof_logits.npy",
}
# Repo's own guard values (canonical_gate_*.json) for cross-check.
REPO_OUTER0 = {"s421": 0.28014842300556586, "s434": 0.07792207792207792,
               "pb115": 0.2634508348794063}


def balanced_accuracy(y_true, y_pred, n_classes=18):
    accs = []
    for c in range(n_classes):
        m = y_true == c
        accs.append(float((y_pred[m] == c).mean()) if m.any() else 0.0)
    return float(np.mean(accs))


def main():
    train = pd.read_csv(WS / "resources/name-that-llm/train.csv")
    y = train["model"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    assert len(y) == 2699
    folds = np.load(WS / "resources/lora-heads/utkarsh-two-stage/folds.npy")
    assert folds.shape == (2699,) and set(np.unique(folds)) == {0, 1, 2, 3, 4}
    print(f"folds bincount: {np.bincount(folds)}")

    out = {}
    for name, path in SIGNALS.items():
        sig = np.load(path)
        assert sig.shape == (2699, 18), (name, sig.shape)
        assert np.isfinite(sig).all(), name
        pred = sig.argmax(axis=1)
        per_fold_acc, per_fold_ba = [], []
        for f in range(5):
            m = folds == f
            per_fold_acc.append(float((pred[m] == y[m]).mean()))
            per_fold_ba.append(balanced_accuracy(y[m], pred[m]))
        overall_acc = float((pred == y).mean())
        overall_ba = balanced_accuracy(y, pred)
        worst = max(per_fold_acc)
        verdict = "PASS" if worst < THRESH else "FAIL"
        out[name] = {
            "per_fold_acc": per_fold_acc,
            "per_fold_ba": per_fold_ba,
            "overall_acc": overall_acc,
            "overall_ba": overall_ba,
            "worst_fold_acc": worst,
            "repo_outer0": REPO_OUTER0[name],
            "f1": verdict,
        }
        print(f"{name:6s} per-fold acc: {[round(a, 4) for a in per_fold_acc]} "
              f"overall acc {overall_acc:.4f} BA {overall_ba:.4f} "
              f"worst {worst:.4f} repo-outer0 {REPO_OUTER0[name]:.4f} F1 {verdict}")

    out_path = ROOT / "tmp" / "night_phase3_f1_plus3.json"
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
