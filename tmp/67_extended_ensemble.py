#!/usr/bin/env python3
"""67_extended_ensemble.py - Discover ALL public LoRA readouts that expose validation
features on the leak-free 539-row outer0 fold, then ensemble them (simple logit average,
no tuning) + the validated Hungarian assignment.

A backbone is included ONLY if its validation features are leak-free w.r.t. its own readout
(fold0/job_k fit excludes its validation rows) AND share the same 539 ids as the reference.
No full-fit ('final/') readout is used for evaluation — those saw all 2699 rows.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").set_index("id")


def hungarian(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.zeros(len(L), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def load_component(vf, rn):
    z = np.load(vf, allow_pickle=True)
    idkey = "ids" if "ids" in z.files else None
    if idkey is None:
        return None
    ids, F = z[idkey].tolist(), z["features"].astype(np.float64)
    r = np.load(rn, allow_pickle=True)
    if "plain_coef" not in r.files:
        return None
    classes = list(r["classes"])
    if not all(c in classes for c in CLASSES):
        return None
    perm = [classes.index(c) for c in CLASSES]
    if F.shape[1] != r["plain_coef"].shape[1]:
        return None
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    return dict(ids=ids, Lp=Lp, F=F, r=r, perm=perm)


# reference fold (claude_head fold0)
ref_base = ROOT / "assets/inputs/lora_heads/fold0"
ref = load_component(ref_base / "validation_features.npz", ref_base / "readouts.npz")
ref_ids = ref["ids"]
y = np.array([CLASSES.index(train.loc[i, "model"]) for i in ref_ids])
g = np.array([train.loc[i, "prompt_id"] for i in ref_ids])
groups = [np.where(g == grp)[0] for grp in dict.fromkeys(g)]
print(f"reference fold: {len(ref_ids)} ids, {len(groups)} prompts")

# discover candidate component directories under all lora input roots
SEARCH_ROOTS = [
    ROOT / "assets/inputs/lora_heads",
    ROOT / "assets/inputs/lora_instyle",
    ROOT / "assets/inputs/ntl_public_heads",
]
candidates = []
for root in SEARCH_ROOTS:
    if not root.exists():
        continue
    for vf in list(root.rglob("validation_features.npz")) + list(root.rglob("valid_features.npz")):
        # skip 'final' (full-fit, contaminated)
        if "final" in vf.parts:
            continue
        rn = vf.parent / "readouts.npz"
        if not rn.exists():
            continue
        candidates.append((vf, rn))
print(f"discovered {len(candidates)} non-final validation-feature components")

comps = {}
for vf, rn in candidates:
    label = str(vf.relative_to(ROOT))
    try:
        d = load_component(vf, rn)
    except Exception as e:
        print(f"  [skip] {label}: {e}")
        continue
    if d is None:
        print(f"  [skip] {label}: schema mismatch")
        continue
    overlap = len(set(d["ids"]) & set(ref_ids))
    print(
        f"  [{label}] n={len(d['ids'])} overlap_with_ref={overlap} "
        f"plain_argmax={balanced_accuracy_score([CLASSES.index(train.loc[i, 'model']) for i in d['ids']], d['Lp'].argmax(1)):.4f}"
    )
    if overlap == len(ref_ids):
        comps[label] = d

print(f"\ncomponents sharing all 539 ref ids: {len(comps)}")
if not comps:
    print("NO COMPONENTS")
    raise SystemExit(0)

# baseline: each component's plain_hungarian
for label, d in comps.items():
    # align to ref order
    pos = {i: k for k, i in enumerate(d["ids"])}
    order = np.array([pos[i] for i in ref_ids])
    L = d["Lp"][order]
    print(f"  {label} plain_hung={balanced_accuracy_score(y, hungarian(L, groups)):.6f}")

# ensemble: simple average of plain logits across all components
Lavg = np.mean(
    [d["Lp"][[{i: k for k, i in enumerate(d["ids"])}[i] for i in ref_ids]] for d in comps.values()],
    axis=0,
)
ba_argmax = balanced_accuracy_score(y, Lavg.argmax(1))
pred = hungarian(Lavg, groups)
ba_hung = balanced_accuracy_score(y, pred)
print(
    f"\nENSEMBLE ({len(comps)} comps) plain_argmax={ba_argmax:.6f} plain_hung={ba_hung:.6f} | >=0.765? {ba_hung >= 0.765}"
)
rng = np.random.default_rng(42)
boots = []
for _ in range(2000):
    s = rng.integers(0, len(y), len(y))
    boots.append(balanced_accuracy_score(y[s], pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap 95% CI = [{lo:.6f}, {hi:.6f}]")
meta = {
    "script": "67_extended_ensemble.py",
    "fold": "539 leak-free outer0",
    "components": list(comps),
    "n_components": len(comps),
    "plain_argmax": float(ba_argmax),
    "plain_hung": float(ba_hung),
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(ba_hung >= 0.765),
}
(OUT / "extended_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/extended_ensemble_meta.json")
print("Experiment 67 complete.")
