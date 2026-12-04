#!/usr/bin/env python3
"""74_oof_centerhung_crossfit.py - ANTI-TUNING GUARD for the 0.760 ensemble.

Build a FULL 2699-row OOF prediction from the 5 public lora24 folds, using the CENTER
readout + Hungarian on each fold's held-out rows (each row scored by a head that never
saw its prompt). Then do LEAKY-FREE CROSS-FITTING of the blend weight between:
  A) center+Hungarian OOF (new, from ntl-public-heads job_0..4)
  B) plain OOF logits (dariushafshar)

For each fold f: learn weight w on the OTHER 4 folds (grid on log-prob blend that
maximizes balanced accuracy), then apply to fold f -> honest OOF estimate. This removes
the 'weight selected on the eval fold' criticism of exp69's 0.4/0.4/0.2.

NOTE: requires ntl-public-heads unzipped. If not present, reports N/D cleanly.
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
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(y)


def hungarian_logits(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.zeros(len(L), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


# --- load center-Hungarian OOF from the 5 lora24 folds ---
base = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
P_center = np.full((N, K), np.nan)
P_plain = np.full((N, K), np.nan)
fold_map_path = None
available = 0
for f in range(5):
    d = base / f"job_{f}"
    vf, rn = d / "valid_features.npz", d / "readouts.npz"
    if not (vf.exists() and rn.exists()):
        print(f"[job{f}] missing")
        continue
    z = np.load(vf, allow_pickle=True)
    ids = z["ids"].tolist()
    F = z["features"].astype(float)
    r = np.load(rn, allow_pickle=True)
    classes = list(r["classes"])
    if not all(c in classes for c in CLASSES):
        print(f"[job{f}] class mismatch")
        continue
    perm = [classes.index(c) for c in CLASSES]
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    if "center_coef" not in r.files:
        print(f"[job{f}] no center_coef")
        continue
    gi = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    groups = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
    Fc = F.copy()
    for idx in groups:
        Fc[idx] -= F[idx].mean(0)
    Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    # Hungarian on center logits -> hard assignment, convert to one-hot probs
    hp = hungarian_logits(Lc, groups)
    Pc_f = np.eye(K)[hp]
    Pc_f = 0.7 * Pc_f + 0.3 * (
        np.exp(Lc - Lc.max(1, keepdims=True))
        / np.exp(Lc - Lc.max(1, keepdims=True)).sum(1, keepdims=True)
    )
    Pp_f = np.exp(Lp - Lp.max(1, keepdims=True)) / np.exp(Lp - Lp.max(1, keepdims=True)).sum(
        1, keepdims=True
    )
    id2row = {str(row.id): k for k, row in enumerate(train.itertuples())}
    rows = np.array([id2row[i] for i in ids])
    P_center[rows] = Pc_f
    P_plain[rows] = Pp_f
    available += 1
    print(f"[job{f}] {len(ids)} rows loaded")

if available < 5 or np.isnan(P_center).any() or np.isnan(P_plain).any():
    print("N/D: incomplete 5-fold center OOF")
    raise SystemExit(0)

# dariushafshar plain OOF logits (second, independent source)
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
fold_d = np.load(ROOT / "assets/inputs/oof_logits/fold_runB_lucasboesen_lora24_s7.npy").astype(int)


def logprob_from(P):
    return np.log(np.clip(P, 1e-9, 1))


LA = logprob_from(P_center)
LB = logprob_from(P_plain)
LC = Loof  # plain logits from dariushafshar


# baseline single sources, with Hungarian per fold
def hung_oof(L, fold):
    pred = np.zeros(N, dtype=int)
    for f in range(5):
        ix = np.where(fold == f)[0]
        hp = hungarian_logits(L[ix], [np.where(g[ix] == p)[0] for p in dict.fromkeys(g[ix])])
        pred[ix] = hp
    return balanced_accuracy_score(y, pred)


ba_A = hung_oof(LA, fold_d)
ba_C = hung_oof(LC, fold_d)
print(f"center-Hung OOF BA={ba_A:.6f} | dariushafshar plain-Hung OOF BA={ba_C:.6f}")

# cross-fitted weights w_A, w_C on log-prob blend; learn on 4 folds, test on 1
ws = np.linspace(0.0, 1.0, 21)
cross_pred = np.zeros(N, dtype=int)
chosen = {}
for f in range(5):
    tr = np.where(fold_d != f)[0]
    te = np.where(fold_d == f)[0]
    best_w, best_ba = None, -1
    for w in ws:
        L = w * LA[tr] + (1 - w) * LC[tr]
        hp = hungarian_logits(L, [np.where(g[tr] == p)[0] for p in dict.fromkeys(g[tr])])
        ba = balanced_accuracy_score(y[tr], hp)
        if ba > best_ba:
            best_ba, best_w = ba, w
    chosen[f] = float(best_w)
    L = best_w * LA[te] + (1 - best_w) * LC[te]
    cross_pred[te] = hungarian_logits(L, [np.where(g[te] == p)[0] for p in dict.fromkeys(g[te])])
    print(f"  fold{f}: chosen w_center={best_w:.2f} (fit BA={best_ba:.4f})")

ba_cross = balanced_accuracy_score(y, cross_pred)
print(f"\nCROSS-FITTED OOF BA = {ba_cross:.6f} | >=0.765? {ba_cross >= 0.765}")
# bootstrap
rng = np.random.default_rng(42)
boots = []
for _ in range(1000):
    s = rng.integers(0, N, N)
    boots.append(balanced_accuracy_score(y[s], cross_pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap IC95 = [{lo:.6f}, {hi:.6f}]")
meta = {
    "script": "74_oof_centerhung_crossfit.py",
    "split": "2699 5-fold OOF (anti-tuning guard)",
    "center_hung_oof": float(ba_A),
    "plain_hung_oof": float(ba_C),
    "chosen_weights": chosen,
    "cross_fitted_ba": float(ba_cross),
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(ba_cross >= 0.765),
    "note": "weights learned on 4 folds, applied to held-out 5th; removes exp69 tuning criticism",
}
(OUT / "oof_centerhung_crossfit_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/oof_centerhung_crossfit_meta.json")
print("Experiment 74 complete.")
