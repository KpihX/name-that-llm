#!/usr/bin/env python3
"""91_second_split_leakfree_ensemble.py - Build the BEST leak-free ensemble on the INDEPENDENT
second split (fivefold outer1, 540 rows, 0 overlap with outer0, prompt-disjoint).

CRITICAL: claude-head / in-style readouts CANNOT be used here (540/540 rows are in their
2160 training set -> exp83 leakage). Only leak-free signals allowed:

  C1 = outer1's OWN center readout (trained on outer0,2,3,4) on centered outer1 features
  P1 = outer1's OWN plain readout on outer1 features
  C2 = per-row S7 center logits: for each outer1 row, the s7 job whose valid_features held
       it out (same job that produced dariushafshar's leak-free plain OOF) -> center_coef
  P2 = dariushafshar OOF plain logits (leak-free, covers all 2699)

Equal-weight ensemble + Hungarian. Also compute the SAME 4 signals on outer0 for an
apples-to-apples comparison, and report whether second split reaches 0.765.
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
tidx = train.set_index("id")
id2row = {str(row.id): k for k, row in enumerate(train.itertuples())}
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"


def hung(L, gr):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


# per-row S7 center logits over all 2699 (each row scored by the job that held it out)
S7_center = np.full((len(train), K), np.nan)
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rows = np.array([id2row[i] for i in ids])
    S7_center[rows] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
print("S7 center coverage:", np.isnan(S7_center).sum(), "NaN")


def eval_split(tag, ids, own_vf, own_rn):
    z = np.load(own_vf, allow_pickle=True)
    r = np.load(own_rn, allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    # own features may be a different set than ids -> align by id
    own_ids = z["ids"].tolist()
    F = z["features"].astype(float)
    idpos = {i: k for k, i in enumerate(own_ids)}
    pos = [idpos[i] for i in ids]
    F = F[pos]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    y = np.array([CLASSES.index(tidx.loc[i, "model"]) for i in ids])
    rows = np.array([id2row[i] for i in ids])
    # C1 own center, P1 own plain
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    C1 = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    P1 = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    # C2 per-row s7 center, P2 dariushafshar plain
    C2 = S7_center[rows]
    P2 = Loof[rows]
    res = {}
    for nm, L in [
        ("own_center", C1),
        ("own_plain", P1),
        ("s7_center", C2),
        ("oof_plain", P2),
        ("ens4", (C1 + P1 + C2 + P2) / 4),
        ("ens_center2", (C1 + C2) / 2),
    ]:
        res[nm] = float(balanced_accuracy_score(y, hung(L, gr)))
    print(f"\n=== {tag} ({len(ids)} rows) ===")
    for k, v in res.items():
        print(f"  {k:14s} {v:.6f}")
    return res


# SECOND SPLIT: fivefold outer1
p1 = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer1"
z1 = np.load(p1 / "validation_features.npz", allow_pickle=True)
outer1_ids = z1["ids"].tolist()
res2 = eval_split(
    "SECOND_SPLIT outer1", outer1_ids, p1 / "validation_features.npz", p1 / "readouts.npz"
)

# REFERENCE: outer0 with the SAME 4-signal recipe (own center/plain + s7 center + oof plain)
p0 = ROOT / "assets/inputs/lora_heads/fold0"
z0 = np.load(p0 / "validation_features.npz", allow_pickle=True)
outer0_ids = z0["ids"].tolist()
res0 = eval_split(
    "REFERENCE outer0 (same 4 signals)",
    outer0_ids,
    p0 / "validation_features.npz",
    p0 / "readouts.npz",
)

meta = {
    "script": "91_second_split_leakfree_ensemble.py",
    "second_split": res2,
    "reference_outer0_same_signals": res0,
    "second_split_ens4_ge_0.765": bool(res2["ens4"] >= 0.765),
    "claude_readout_used": False,
    "note": "second split uses ONLY leak-free signals (own readout + s7 per-row center + oof plain); claude/instyle excluded (540/540 in their train = exp83 leak)",
}
(OUT / "second_split_leakfree_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print(f"\nSECOND SPLIT ens4 = {res2['ens4']:.6f} | >=0.765? {res2['ens4'] >= 0.765}")
print("saved assets/outputs/second_split_leakfree_ensemble_meta.json")
print("Experiment 91 complete.")
