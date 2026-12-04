#!/usr/bin/env python3
"""240 - GLM-4-9B (mathleteutd glm9v3_f*) outer0 contamination prefilter.

Adapted from tmp/153_outer0_prefilter.py (project guard logic) for GLM-4-9B geometry.
Convention follows tmp/113_extract_llama_f0.py: tokenize add_special_tokens=False, no EOS
(meta cfg eos_id=null), mask first token, per-depth LayerNorm on masked-mean hidden states,
concat -> 32768-d, centered readout = per-row centering (z - z.mean(1)).

Score the 539 project outer0 rows with each of the 5 fold adapters. A fold that never saw
those prompts yields the honest (low) F1; folds that trained on them memorize -> high F1.
MIN across the 5 folds = conservative leak-free F1 estimate.
F1 >= 0.75 on ALL folds => REJECT (contaminated and/or fold-split not aligned to outer0).
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/home/kpihx/Labs/Pro/Kaggle/name-that-llm")
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/var/tmp/glm9b_base/glm4_9b_trunc25")
ADP_ROOT = Path("/var/tmp/glm9b_adapters")
ALL_FOLDS = ["glm9v3_f0", "glm9v3_f1", "glm9v3_f2", "glm9v3_f3", "glm9v3_f4"]
FOLDS = sys.argv[2:] if len(sys.argv) > 2 else ALL_FOLDS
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
KEEP, MAXLEN = 20, 384
POOL = [2, 4, 6, 8, 10, 12, 16, 20]
CLEAN_REF = 0.4838

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
z0 = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
rows = np.array([id2row[i] for i in z0["ids"].tolist()])
texts = train["text"].astype(str).tolist()
print(f"base={BASE} outer0_rows={len(rows)} keep={KEEP} pool={POOL} maxlen={MAXLEN}", flush=True)

if torch.cuda.is_available():
    dev, dtype = "cuda:0", torch.bfloat16
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    dev, dtype = "xpu", torch.bfloat16
else:
    dev, dtype = "cpu", torch.float32
print(f"device={dev} dtype={dtype}", flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
cfg = AutoConfig.from_pretrained(BASE)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
print(
    f"cfg: model_type={cfg.model_type} hidden={cfg.hidden_size} layers={cfg.num_hidden_layers}",
    flush=True,
)
trunk = AutoModel.from_pretrained(BASE, config=cfg, dtype=dtype).eval().to(dev)

ids = [
    tok(texts[i], add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"]
    for i in rows
]
batches = [
    tok.pad({"input_ids": ids[s : s + 8]}, return_tensors="pt") for s in range(0, len(ids), 8)
]

PARTIAL = OUT / "glm9b_outer0_prefilter_partial.json"
results = json.load(open(PARTIAL)) if PARTIAL.exists() else {}
for fold in FOLDS:
    if fold in results:
        print(f"{fold}: cached {results[fold]}", flush=True)
        continue
    adp = ADP_ROOT / fold
    meta = json.load(open(adp / "meta.json"))
    labels = meta.get("labels", CLASSES)
    perm = [labels.index(c) for c in CLASSES]
    heads = torch.load(adp / "heads.pt", map_location="cpu", weights_only=False)
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
    norms.load_state_dict({k[6:]: v for k, v in heads.items() if k.startswith("norms.")})
    norms = norms.to(dev).float()
    Wp, bp = heads["plain.weight"].float().to(dev), heads["plain.bias"].float().to(dev)
    Wc, bc = heads["centered.weight"].float().to(dev), heads["centered.bias"].float().to(dev)
    model = PeftModel.from_pretrained(trunk, adp).eval().to(dev)
    Lp, Lc = [], []
    t0 = time.time()
    for bi, b in enumerate(batches):
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad():
            hs = model(**b, output_hidden_states=True, use_cache=False).hidden_states
            m = b["attention_mask"].unsqueeze(-1).float()
            m[:, 0] = 0
            z = torch.cat(
                [
                    nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                    for L, nm in zip(POOL, norms)
                ],
                -1,
            )
            zc = z - z.mean(1, keepdims=True)
            lp = (z @ Wp.T + bp)[:, perm].float().cpu().numpy()
            lc = (zc @ Wc.T + bc)[:, perm].float().cpu().numpy()
        Lp.append(lp)
        Lc.append(lc)
        if bi % 20 == 0:
            print(f"  {fold} batch {bi}/{len(batches)} ({time.time() - t0:.0f}s)", flush=True)
        del hs, z, zc
        gc.collect()
        if dev == "cuda:0":
            torch.cuda.empty_cache()
        elif dev == "xpu":
            torch.xpu.empty_cache()
    Lp, Lc = np.concatenate(Lp, 0), np.concatenate(Lc, 0)
    ap = float((Lp.argmax(1) == y[rows]).mean())
    ac = float((Lc.argmax(1) == y[rows]).mean())
    results[fold] = {"plain": ap, "centered": ac, "perm_identity": perm == list(range(18))}
    json.dump(results, open(OUT / "glm9b_outer0_prefilter_partial.json", "w"), indent=2)
    print(
        f"{fold}: outer0 plain={ap:.4f} centered={ac:.4f} ({time.time() - t0:.1f}s) "
        f"{'PASS' if ac < 0.75 else 'REJECT'}",
        flush=True,
    )
    del model, norms, Wp, bp, Wc, bc
    gc.collect()
    if dev == "cuda:0":
        torch.cuda.empty_cache()
    elif dev == "xpu":
        torch.xpu.empty_cache()

mins = {rk: min(v[rk] for v in results.values()) for rk in ["plain", "centered"]}
verdict = {rk: ("PASS" if mins[rk] < 0.75 else "REJECT") for rk in mins}
out = {
    "candidate": "mathleteutd/ntl-two-stage-lora24-members-q8-glm9::glm9v3",
    "clean_ref": CLEAN_REF,
    "per_fold": results,
    "min_outer0": mins,
    "verdict": verdict,
    "note": "min over 5 folds = conservative leak-free F1; all>=0.75 => reject",
}
json.dump(out, open(OUT / "glm9b_outer0_prefilter_meta.json", "w"), indent=2)
print("SAVED", json.dumps(mins), "verdict", verdict, flush=True)
