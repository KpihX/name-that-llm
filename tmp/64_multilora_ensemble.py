#!/usr/bin/env python3
"""64_multilora_ensemble.py - Blend multiple independent public LoRA readouts on the
leak-free outer0 539-row fold, then apply the validated center+Hungarian transform.

Each LoRA's fold0 adapter was trained on the OTHER 2160 rows -> validation features are
leak-free. Plain readout reproduces published BA (0.4838 claude-head). All readouts are
pretrained; center/Hungarian are label-free structural transforms. No fold tuning for the
ensemble weight (simple average); any selected config is reconfirmed on independent folds.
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
cidx = {c: i for i, c in enumerate(CLASSES)}

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").set_index("id")


def load_lora(base):
    """Return (ids, F_center_logits, F_plain_logits) for a LoRA fold0 on the 539 fold."""
    base = Path(base)
    z = np.load(base / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(np.float64)
    r = np.load(base / "readouts.npz", allow_pickle=True)
    classes = list(r["classes"])
    # align readout classes to canonical order
    perm = [classes.index(c) for c in CLASSES]
    if any(c not in classes for c in CLASSES):
        return None
    y = np.array([cidx[train.loc[i, "model"]] for i in ids])
    g = np.array([train.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(g == grp)[0] for grp in dict.fromkeys(g)]
    # centered features (label-free)
    Fc = F.copy()
    for idx in groups:
        Fc[idx] -= F[idx].mean(0, keepdims=True)
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    return dict(ids=ids, F=F, Lp=Lp, Lc=Lc, y=y, groups=groups)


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


def softmax(L):
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


LORAS = {
    "claude_head": ROOT / "assets/inputs/lora_heads/fold0",
    "instyle": ROOT / "assets/inputs/lora_instyle/fold0",
}
loaded = {}
for name, base in LORAS.items():
    if not (base / "validation_features.npz").exists():
        print(f"[skip] {name}: not present yet")
        continue
    d = load_lora(base)
    if d is None:
        print(f"[skip] {name}: class mismatch")
        continue
    loaded[name] = d
    print(
        f"[load] {name}: n={len(d['ids'])} plain_argmax={balanced_accuracy_score(d['y'], d['Lp'].argmax(1)):.6f} "
        f"center_hung={balanced_accuracy_score(d['y'], hungarian(d['Lc'], d['groups'])):.6f}"
    )

if not loaded:
    print("NO LORA AVAILABLE")
    raise SystemExit(0)

ref = loaded["claude_head"]
ids_ref, y, groups = ref["ids"], ref["y"], ref["groups"]
results = {}

# 1) single-LoRA baselines (already validated)
for name, d in loaded.items():
    results[f"{name}_center_hung"] = float(
        balanced_accuracy_score(d["y"], hungarian(d["Lc"], d["groups"]))
    )

# 2) ensemble: align by id, average logits (temperature-free), then center+Hungarian
common = set(ids_ref)
for name, d in loaded.items():
    common &= set(d["ids"])
common = sorted(common)
print(f"common ids across loaded LoRAs: {len(common)}")
if len(common) == len(ids_ref) and len(loaded) >= 2:
    pos = {i: k for k, i in enumerate(ids_ref)}
    idx_ref = np.array([pos[i] for i in common])
    idx_map = {}
    for name, d in loaded.items():
        p = {i: k for k, i in enumerate(d["ids"])}
        idx_map[name] = np.array([p[i] for i in common])
    yc = y[idx_ref]
    # rebuild groups on common set
    gref = np.array([train.loc[i, "prompt_id"] for i in common])
    gc = [np.where(gref == grp)[0] for grp in dict.fromkeys(gref)]
    # average plain and center logits separately
    Lp_avg = np.mean([loaded[n]["Lp"][idx_map[n]] for n in loaded], axis=0)
    Lc_avg = np.mean([loaded[n]["Lc"][idx_map[n]] for n in loaded], axis=0)
    results["ensemble_plain_argmax"] = float(balanced_accuracy_score(yc, Lp_avg.argmax(1)))
    results["ensemble_plain_hung"] = float(balanced_accuracy_score(yc, hungarian(Lp_avg, gc)))
    results["ensemble_center_argmax"] = float(balanced_accuracy_score(yc, Lc_avg.argmax(1)))
    pred = hungarian(Lc_avg, gc)
    results["ensemble_center_hung"] = float(balanced_accuracy_score(yc, pred))
    print(
        f"\nENSEMBLE plain_argmax={results['ensemble_plain_argmax']:.6f} center_hung={results['ensemble_center_hung']:.6f}"
    )
    # bootstrap
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(2000):
        s = rng.integers(0, len(yc), len(yc))
        boots.append(balanced_accuracy_score(yc[s], pred[s]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"bootstrap 95% CI = [{lo:.6f}, {hi:.6f}]")
else:
    lo = hi = None
    pred = hungarian(ref["Lc"], groups)
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(2000):
        s = rng.integers(0, len(y), len(y))
        boots.append(balanced_accuracy_score(y[s], pred[s]))
    lo, hi = np.percentile(boots, [2.5, 97.5])

best_k = max(results, key=lambda k: results[k])
best = results[best_k]
print(f"\nBEST {best_k} = {best:.6f} | >=0.765? {best >= 0.765}")
meta = {
    "script": "64_multilora_ensemble.py",
    "fold": "lora24 outer0 539 leak-free",
    "loras_loaded": list(loaded),
    "results": results,
    "best_key": best_k,
    "best": float(best),
    "bootstrap_ci": [float(lo), float(hi)] if lo is not None else None,
    "ge_target": bool(best >= 0.765),
    "caveat": "simple average, no weight tuning; reconfirm on independent folds before promotion",
}
(OUT / "multilora_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/multilora_ensemble_meta.json")
print("Experiment 64 complete.")
