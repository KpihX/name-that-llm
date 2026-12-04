#!/usr/bin/env python3
"""54_embedding_group_center.py - Prompt-group CENTRING on cached Qwen3-4B embeddings.

NEW idea: the APEX SOTA uses `sparse_group_centre` (subtract each prompt's group mean)
to remove prompt semantics and isolate model style. We tested group centring only on
TF-IDF (exp46b: 0.27) — NEVER on dense embeddings. Cached embeddings exist from exp44:
  assets/outputs/E_official_fit.npy  (2160, 2560)  Qwen3-Embedding-4B, fit prompts
  assets/outputs/E_holdout.npy       ( 539, 2560)  Qwen3-Embedding-4B, 30 holdout prompts
  assets/outputs/qwen_embeds_matched.npz -> E_official (2699,1024) Qwen3-Embedding-0.6B

Protocol (leak-free): fit on official 120 prompts (2160 rows), eval on 539 disjoint prompts.
Group centring uses ONLY unlabeled text (embeddings of the 18 passages of a prompt),
never labels — transductive but zero label leakage, faithful to apex sparse_group_centre.
"""

import warnings

warnings.filterwarnings("ignore")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
HOLD_IDS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
is_hold = train["prompt_id"].isin(HOLD_IDS).values
classes = np.array(sorted(train["model"].unique()))
cidx = {c: i for i, c in enumerate(classes)}
y_all = np.array([cidx[c] for c in train["model"]])
fit_idx = np.where(~is_hold)[0]
hold_idx = np.where(is_hold)[0]
print(f"fit rows={len(fit_idx)} holdout rows={len(hold_idx)} classes={len(classes)}")


def group_center(E, prompt_ids):
    """Subtract each prompt's mean embedding (unlabeled text only). Returns centred E."""
    E = np.asarray(E, dtype=np.float64)
    out = E.copy()
    for p in np.unique(prompt_ids):
        idx = np.where(prompt_ids == p)[0]
        if len(idx) > 1:
            out[idx] -= E[idx].mean(axis=0, keepdims=True)
    return out


def eval_heads(Efit, Ehold, yfit, yhold, tag, scale=True):
    if scale:
        sc = StandardScaler().fit(Efit)
        Efit, Ehold = sc.transform(Efit), sc.transform(Ehold)
    res = {}
    for name, clf in [
        ("lr_C1", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
        ("lr_C0.1", LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)),
        ("lsvc_C0.5", LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, dual=True)),
    ]:
        clf.fit(Efit, yfit)
        p = (
            clf.decision_function(Ehold)
            if hasattr(clf, "decision_function")
            else clf.predict_proba(Ehold)
        )
        if p.ndim == 1:
            pred = (p > 0).astype(int)
        else:
            pred = p.argmax(1)
        ba = balanced_accuracy_score(yhold, pred)
        res[name] = float(ba)
        print(f"  [{tag}] {name}: holdout BA={ba:.6f}")
    return res


results = {}

# --- Source 1: Qwen3-Embedding-4B (2560-d) ---
p4fit, p4hold = OUT / "E_official_fit.npy", OUT / "E_holdout.npy"
if p4fit.exists() and p4hold.exists():
    E4f = np.load(p4fit)
    E4h = np.load(p4hold)
    print(f"\n4B embeddings: fit={E4f.shape} holdout={E4h.shape}")
    if len(E4f) == len(fit_idx) and len(E4h) == len(hold_idx):
        pf = train.loc[fit_idx, "prompt_id"].values
        ph = train.loc[hold_idx, "prompt_id"].values
        yf, yh = y_all[fit_idx], y_all[hold_idx]
        results["4b_raw"] = eval_heads(E4f, E4h, yf, yh, "4b_raw")
        Ec_f, Ec_h = group_center(E4f, pf), group_center(E4h, ph)
        results["4b_group_centred"] = eval_heads(Ec_f, Ec_h, yf, yh, "4b_group_centred")
    else:
        print("  4B row counts != fit/hold indices; cannot align reliably — skip")

# --- Source 2: Qwen3-Embedding-0.6B (1024-d), from cached npz ---
p06 = OUT / "qwen_embeds_matched.npz"
if p06.exists():
    z = np.load(p06)
    E06 = z["E_official"]  # (2699,1024), all official in train.csv order
    print(f"\n0.6B embeddings: {E06.shape}")
    if E06.shape[0] == len(train):
        E06f, E06h = E06[fit_idx], E06[hold_idx]
        yf, yh = y_all[fit_idx], y_all[hold_idx]
        pf, ph = train.loc[fit_idx, "prompt_id"].values, train.loc[hold_idx, "prompt_id"].values
        results["06b_raw"] = eval_heads(E06f, E06h, yf, yh, "06b_raw")
        Ec_f, Ec_h = group_center(E06f, pf), group_center(E06h, ph)
        results["06b_group_centred"] = eval_heads(Ec_f, Ec_h, yf, yh, "06b_group_centred")
    else:
        print("  0.6B rows != official rows — skip")

flat = {f"{src}/{head}": ba for src, d in results.items() for head, ba in d.items()}
best = max(flat.items(), key=lambda kv: kv[1]) if flat else ("none", 0.0)
print(f"\n=== VERDICT ===")
print(
    f"best={best[0]} BA={best[1]:.6f} | >=0.765? {best[1] >= 0.765} | vs honest baseline 0.582184: {best[1] - 0.582184:+.6f}"
)

meta = {
    "script": "54_embedding_group_center.py",
    "goal": "prompt-group centring on cached dense embeddings (apex sparse_group_centre idea, never tested on embeddings locally)",
    "protocol": "fit=2160 official rows (120 prompts); holdout=539 rows (30 disjoint prompts); group means from unlabeled embeddings only (zero label leakage)",
    "per_source": results,
    "flat": flat,
    "best": best[0],
    "best_ba": best[1],
    "ge_target": bool(best[1] >= 0.765),
    "caveat": "transductive group centring assumes test has prompt groups of passages; visible test.csv is a 3-row stub",
}
(OUT / "embedding_group_center_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/embedding_group_center_meta.json")
print("Experiment 54 complete.")
