#!/usr/bin/env python3
"""142 - OSST-style signal (arxiv 2510.13302) with local Qwen3-0.6B evaluator.
For each target row x and each of 18 candidate models m, compute mean log P(x | ref_m)
where ref_m is a passage authored by m from a DIFFERENT fold (leak-free by construction).
Features = 18-dim centered per row. Then OOF LR readout -> logits. Apply triple filter.
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
MD = ROOT / "assets/models/qwen3-embedding-0.6b"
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
texts = train["text"].astype(str).tolist()
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")


def ram_pct():
    tot = avail = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            tot = int(line.split()[1])
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1])
    return 100 * (1 - avail / tot)


tok = AutoTokenizer.from_pretrained(MD)
model = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.float32).to("xpu").eval()
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
print(f"model loaded RAM={ram_pct():.0f}%", flush=True)

# pre-tokenize texts
ids = [
    tok(t, add_special_tokens=False, truncation=True, max_length=256)["input_ids"] for t in texts
]
CACHE = OUT / "cache_osst"
CACHE.mkdir(exist_ok=True, parents=True)
BS = 8


def ram_pct2():
    return ram_pct()


def score_pairs(target_ids, ref_ids_list):
    """For one target and K refs, return mean log P(target | ref_m)."""
    out = []
    for ref in ref_ids_list:
        inp = (ref + [tok.eos_token_id] + target_ids)[:512]
        n_ref = len(ref) + 1
        with torch.no_grad():
            b = tok.pad({"input_ids": [inp]}, return_tensors="pt").to("xpu")
            logits = model(**b).logits[0].float()
            lp = torch.log_softmax(logits[:-1], dim=-1)
            toks = torch.tensor(inp[1:], device="xpu")
            sel = lp[torch.arange(n_ref - 1, len(inp) - 1, device="xpu"), toks]
            out.append(float(sel.mean()))
    return np.array(out)


done = 0
F = np.full((len(texts), K), np.nan)
for f in range(5):
    cf = CACHE / f"fold{f}.npy"
    if cf.exists():
        F[folds == f] = np.load(cf)
        print(f"fold{f} reuse", flush=True)
        continue
    if ram_pct() > 75:
        print(f"MEMGUARD at fold{f} RAM={ram_pct():.0f}%", flush=True)
        break
    rows = np.where(folds == f)[0]
    # references: for each model m, pick one row from a DIFFERENT fold
    refs = []
    for m in range(K):
        cand = [i for i in range(len(texts)) if folds[i] != f and y[i] == m]
        if not cand:
            cand = [i for i in range(len(texts)) if folds[i] != f]
        rng = np.random.default_rng(1000 + f * 100 + m)
        refs.append(ids[int(rng.choice(cand))])
    sub = np.zeros((len(rows), K), float)
    for j, i in enumerate(rows):
        sub[j] = score_pairs(ids[i], refs)
        if (j + 1) % 20 == 0:
            print(f"  fold{f} {j + 1}/{len(rows)} RAM={ram_pct():.0f}%", flush=True)
    tmp = CACHE / f"fold{f}.tmp"
    np.save(tmp, sub)
    os.replace(str(tmp), str(cf))
    F[rows] = sub
    print(f"fold{f} SAVED RAM={ram_pct():.0f}%", flush=True)

need = sum(1 for f in range(5) if not (CACHE / f"fold{f}.npy").exists())
print(f"missing folds {need}", flush=True)
if need > 0:
    print("INCOMPLETE", flush=True)
    raise SystemExit(0)
# center per row
Fc = F - F.mean(1, keepdims=True)
np.save(OUT / "osst_features.npy", Fc)
# OOF readout via LR fit on 4 folds predict 5th (using F as features)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

L = np.full((N := [len(texts)][0], K), np.nan)
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    sc = StandardScaler().fit(Fc[tr])
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(
        sc.transform(Fc[tr]), y[tr]
    )
    L[te] = m.predict_log_proba(sc.transform(Fc[te]))
np.save(OUT / "osst_oof_logits.npy", L)
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(len(texts), bool)
m0[o0] = True
print(
    f"OSST full={float((L.argmax(1) == y).mean()):.4f} outer0={float((L[m0].argmax(1) == y[m0]).mean()):.4f} rest={float((L[~m0].argmax(1) == y[~m0]).mean()):.4f}",
    flush=True,
)
json.dump(
    {"full": float((L.argmax(1) == y).mean()), "outer0": float((L[m0].argmax(1) == y[m0]).mean())},
    open(OUT / "osst_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
