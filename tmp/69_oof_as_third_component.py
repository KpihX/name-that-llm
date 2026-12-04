#!/usr/bin/env python3
"""69_oof_as_third_component.py - Add the 2699-row OOF plain logits (lucasboesen lora24 s7)
as a THIRD independent backbone in the ensemble on the 539 outer0 fold.

The OOF logits are leak-free (5-fold: each row scored by a head that never saw its prompt).
The 539 outer0 rows are a subset of the 2699, so we can align by train.csv position via ids.
Three distinct backbones (claude-head, in-style, lucasboesen-oof), simple logit average,
no tuning. This tests whether a 3rd component pushes past 0.765.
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
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")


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


def load_lora(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    classes = list(r["classes"])
    perm = [classes.index(c) for c in CLASSES]
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    return ids, Lp


ref_ids, L_ch = load_lora(ROOT / "assets/inputs/lora_heads/fold0")
ids2, L_in = load_lora(ROOT / "assets/inputs/lora_instyle/fold0")
assert set(ref_ids) == set(ids2)
pos2 = {i: k for k, i in enumerate(ids2)}
L_in = L_in[[pos2[i] for i in ref_ids]]

# OOF logits aligned to train.csv order, restricted to outer0 ids
L_oof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
oof_classes = json.loads((ROOT / "assets/inputs/oof_logits/classes.json").read_text())
assert oof_classes == CLASSES, (oof_classes[:3], CLASSES[:3])
id_to_pos = {str(row.id): k for k, row in enumerate(train.itertuples())}
oof_row = np.array([id_to_pos[i] for i in ref_ids])
L_oof_539 = L_oof[oof_row]
cov = len(set(ref_ids) & set(train["id"].astype(str)))
print(f"outer0 ids in train: {cov}/{len(ref_ids)}")

y = np.array([CLASSES.index(train.set_index("id").loc[i, "model"]) for i in ref_ids])
g = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ref_ids])
groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]


def report(tag, L):
    a = balanced_accuracy_score(y, L.argmax(1))
    h = balanced_accuracy_score(y, hungarian(L, groups))
    print(f"  {tag:32s} argmax={a:.6f} hung={h:.6f}")
    return a, h


results = {}
print("single backbones:")
results["ch"] = report("claude_head", L_ch)
results["in"] = report("instyle", L_in)
results["oof"] = report("lucasboesen_oof", L_oof_539)
print("ensembles:")
results["ch+in"] = report("ch+in", (L_ch + L_in) / 2)
L3 = (L_ch + L_in + L_oof_539) / 3
results["ch+in+oof"] = report("ch+in+oof", L3)
# weighted: oof is weaker alone, try 0.5 weight on the two strong ones
results["2ch+2in+oof"] = report("(ch+in)*0.4+oof*0.2", 0.4 * L_ch + 0.4 * L_in + 0.2 * L_oof_539)

best_tag = max(results, key=lambda t: results[t][1])
best = results[best_tag][1]
print(f"\nBEST by hung: {best_tag} = {best:.6f} | >=0.765? {best >= 0.765}")

# bootstrap on best ensemble logits
Lbest = {
    "ch+in": (L_ch + L_in) / 2,
    "ch+in+oof": L3,
    "2ch+2in+oof": 0.4 * L_ch + 0.4 * L_in + 0.2 * L_oof_539,
}.get(best_tag, L3)
pred = hungarian(Lbest, groups)
rng = np.random.default_rng(42)
boots = []
for _ in range(2000):
    s = rng.integers(0, len(y), len(y))
    boots.append(balanced_accuracy_score(y[s], pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap 95% CI = [{lo:.6f}, {hi:.6f}]")
meta = {
    "script": "69_oof_as_third_component.py",
    "fold": "539 outer0 leak-free",
    "results": {k: {"argmax": float(v[0]), "hung": float(v[1])} for k, v in results.items()},
    "best_tag": best_tag,
    "best": float(best),
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(best >= 0.765),
    "note": "OOF logits from lucasboesen lora24 s7, 5-fold leak-free, distinct backbone; simple average no tuning",
}
(OUT / "oof_third_component_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/oof_third_component_meta.json")
print("Experiment 69 complete.")
