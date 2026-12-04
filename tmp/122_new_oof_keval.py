#!/usr/bin/env python3
"""122 - Evaluate new OOF signals (Mistral7B, OLMo2-7B) in the LB-correlated k=2 regime.
Also blend with the existing 6-signal OOF stack and measure argmax + k=2 Hungarian.
LOGITS are OOF by construction (each row predicted by a model not trained on it).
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
Lstack = np.load(OUT / "oof_stack_logits.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def load_oof(f):
    d = pd.read_csv(ROOT / "assets/inputs/new_oof" / f)
    P = np.zeros((len(train), K), dtype=float)
    cols = list(d.columns)
    vals = d[CLASSES].values
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-9, 1))


LM = load_oof("oof_mistral7b.csv")
LO = load_oof("oof_olmo2_7b.csv")
print("loaded OOF matrices", LM.shape, LO.shape, flush=True)


def hungarian(Ls, gr):
    P = np.exp(Ls - Ls.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(Ls), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[idx, :], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = b
    return out


def ba_mixed(Ls, gr, yy):
    hp = hungarian(Ls, gr)
    pred = Ls.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(yy, pred))


def keval(Ls, k=2, nseed=20):
    a = []
    h = []
    for seed in range(nseed):
        rng = np.random.default_rng(seed)
        sel = []
        gr = []
        for idx in groups:
            s = rng.choice(idx, size=min(k, len(idx)), replace=False)
            sel.extend(s.tolist())
            gr.append(np.arange(len(sel) - len(s), len(sel)))
        sel = np.array(sel)
        yy = y[sel]
        a.append(float(balanced_accuracy_score(yy, Ls[sel].argmax(1))))
        h.append(ba_mixed(Ls[sel], gr, yy))
    return float(np.mean(a)), float(np.mean(h))


sigs = {
    "stack6": Lstack,
    "mistral": LM,
    "olmo2": LO,
    "mistral+olmo2": 0.5 * (LM / np.abs(LM).mean() + LO / np.abs(LO).mean()),
}
res = {}
for name, Ls in sigs.items():
    fa = float(balanced_accuracy_score(y, Ls.argmax(1)))
    fh = float(ba_mixed(Ls, groups, y))
    k2a, k2h = keval(Ls, 2)
    res[name] = {"full_argmax": fa, "full_hung": fh, "k2_argmax": k2a, "k2_hung": k2h}
    print(
        f"{name:16s} full arg={fa:.4f} hung={fh:.4f} | k2 arg={k2a:.4f} hung={k2h:.4f}", flush=True
    )

# blend stack6 + new signals on raw argmax (target = k2)
A = Lstack / np.abs(Lstack).mean()
B = res and (0.5 * (LM / np.abs(LM).mean() + LO / np.abs(LO).mean()))
best = None
for w in np.arange(0, 1.01, 0.1):
    Lr = (1 - w) * A + w * B
    k2a, k2h = keval(Lr, 2)
    if best is None or k2a > best[1]:
        best = (w, k2a, k2h)
    print(f"  w_new={w:.1f} k2 arg={k2a:.4f} hung={k2h:.4f}", flush=True)
res["blend_best"] = {
    "w_new": float(best[0]),
    "k2_argmax": float(best[1]),
    "k2_hung": float(best[2]),
}
print(
    f"BEST blend w={best[0]:.1f} k2_arg={best[1]:.4f} | target 0.765? {best[1] >= 0.765}",
    flush=True,
)
meta = {
    "script": "122_new_oof_keval.py",
    "by_signal": res,
    "note": "k=2 subsampled BA is the LB-correlated proxy (r=0.91 per field reports); full-18 Hungarian is inflation",
}
(OUT / "new_oof_keval_meta.json").write_text(json.dumps(meta, indent=2))
print("saved", flush=True)
