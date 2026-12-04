#!/usr/bin/env python3
"""70_plain_on_centered_ensemble.py - Test plain_coef applied to PROMPT-CENTERED features,
then Hungarian. exp65b showed plain-on-centered argmax 0.5267 vs plain-on-raw 0.4838,
but this was never pushed through the Hungarian assignment. Label-free structural transform.

Also test: ensemble of {plain-on-centered, center_coef} logits across claude-head + in-style
+ OOF plain logits (3rd backbone), simple averages, no weight tuning.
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


def load(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    classes = list(r["classes"])
    perm = [classes.index(c) for c in CLASSES]
    y = np.array([CLASSES.index(train.loc[i, "model"]) for i in ids])
    g = np.array([train.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]
    Fc = F.copy()
    for idx in groups:
        Fc[idx] -= F[idx].mean(0)
    Lp_raw = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    Lp_cen = (Fc @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    Lc_cen = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    return dict(ids=ids, groups=groups, y=y, Lp_raw=Lp_raw, Lp_cen=Lp_cen, Lc_cen=Lc_cen)


ch = load(ROOT / "assets/inputs/lora_heads/fold0")
ins = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(ins["ids"])}
order = [pos[i] for i in ch["ids"]]
for key in ["Lp_raw", "Lp_cen", "Lc_cen"]:
    ins[key] = ins[key][order]
y, groups = ch["y"], ch["groups"]

# OOF third backbone (plain logits aligned to train order)
L_oof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
id_to_pos = {
    str(r.id): k
    for k, r in enumerate(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").itertuples())
}
L_oof_539 = L_oof[[id_to_pos[i] for i in ch["ids"]]]


def rep(tag, L):
    a = balanced_accuracy_score(y, L.argmax(1))
    h = balanced_accuracy_score(y, hungarian(L, groups))
    print(f"  {tag:38s} argmax={a:.6f} hung={h:.6f}")
    return a, h


results = {}
print("single transforms:")
results["ch_plain_raw"] = rep("claude_head plain raw", ch["Lp_raw"])
results["ch_plain_centered"] = rep("claude_head plain CENTERED", ch["Lp_cen"])
results["ch_center_centered"] = rep("claude_head center CENTERED", ch["Lc_cen"])
print("ensembles (no tuning, equal weights):")
E1 = (ch["Lp_cen"] + ins["Lp_cen"]) / 2
results["ens_plain_centered"] = rep("ch+in plain-centered", E1)
E2 = (ch["Lp_cen"] + ins["Lp_cen"] + L_oof_539) / 3
results["ens_plain_centered+oof"] = rep("ch+in plain-centered + oof", E2)
E3 = (ch["Lp_raw"] + ins["Lp_raw"] + L_oof_539) / 3
results["ens_plain_raw+oof"] = rep("ch+in plain-raw + oof", E3)
E4 = (ch["Lc_cen"] + ins["Lc_cen"] + L_oof_539) / 3
results["ens_center_centered+oof"] = rep("ch+in center-centered + oof", E4)
E5 = (ch["Lp_cen"] + ch["Lc_cen"] + ins["Lp_cen"] + ins["Lc_cen"] + L_oof_539) / 5
results["ens_all5"] = rep("ch+in (plainC+centerC) + oof", E5)

best_tag = max(results, key=lambda t: results[t][1])
best = results[best_tag][1]
print(f"\nBEST hung: {best_tag} = {best:.6f} | >=0.765? {best >= 0.765}")
EMAP = {
    "ens_plain_centered": E1,
    "ens_plain_centered+oof": E2,
    "ens_plain_raw+oof": E3,
    "ens_center_centered+oof": E4,
    "ens_all5": E5,
}
Lbest = EMAP.get(best_tag, E2)
pred = hungarian(Lbest, groups)
rng = np.random.default_rng(42)
boots = []
for _ in range(2000):
    s = rng.integers(0, len(y), len(y))
    boots.append(balanced_accuracy_score(y[s], pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap 95% CI = [{lo:.6f}, {hi:.6f}]")
meta = {
    "script": "70_plain_on_centered_ensemble.py",
    "fold": "539 outer0 leak-free",
    "results": {k: {"argmax": float(v[0]), "hung": float(v[1])} for k, v in results.items()},
    "best_tag": best_tag,
    "best": float(best),
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(best >= 0.765),
    "note": "plain-on-centered is label-free structural (prompt mean subtraction); equal-weight ensembles, no tuning",
}
(OUT / "plain_centered_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/plain_centered_ensemble_meta.json")
print("Experiment 70 complete.")
