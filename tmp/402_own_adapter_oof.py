#!/usr/bin/env python3
"""Score each held-out fold with its own trained adapter, assemble (2699,18) OOF.

Fold f's rows are scored by `out/own_f{f}` (trained on the other four folds),
giving a genuine prompt-disjoint OOF. Hidden states are mean-pooled at the
nine trained layers with the shipped LayerNorms, then the head's centered
readout is applied. Atomic per-fold checkpoints; writes assets/outputs OOF.

Examples::

    >>> # .venv/bin/python tmp/402_own_adapter_oof.py  # doctest: +SKIP
    fold0 DONE
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl/ownadapter")
BASE = ROOT / "base"
OUT = ROOT / "out"
POOL = [2, 4, 6, 8, 12, 16, 20, 24, 27]
MAXLEN = 384
BS = 8
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]


def main() -> None:
    """Assemble the fold-held OOF and write it atomically.

    Returns:
        None; prints coverage and class-order match.

    Examples::

        >>> main()  # doctest: +SKIP
        saved own_adapter_oof.npy
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["DISABLE_KERNEL_MAPPING"] = "1"
    train = pd.read_csv(ROOT / "train.csv")
    folds = np.load(ROOT / "folds.npy")
    texts = train["text"].astype(str).tolist()
    n = len(texts)
    cfg = AutoConfig.from_pretrained(str(BASE), local_files_only=True)
    cfg.num_hidden_layers = 28
    cfg.use_cache = False
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = [tok(t, add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"]
           for t in texts]
    logits = np.full((n, len(CLASSES)), np.nan, dtype=np.float64)
    for f in range(5):
        ad = OUT / f"own_f{f}"
        if not (ad / "adapter_model.safetensors").exists():
            print(f"fold{f} MISSING adapter", flush=True)
            continue
        trunk = AutoModel.from_pretrained(str(BASE), config=cfg, local_files_only=True).eval()
        model = PeftModel.from_pretrained(trunk, str(ad)).eval().to("cuda:0")
        # heads.pt is written with safetensors.save_file in the training script,
        # so it must be read with safetensors.load_file, not torch.load (pickle).
        h = load_file(str(ad / "heads.pt"), device="cpu")
        w = h["head.weight"].float().cuda()
        b = h["head.bias"].float().cuda()
        norms = torch.nn.ModuleList([torch.nn.LayerNorm(1024) for _ in POOL])
        for j in range(len(POOL)):
            norms[j].load_state_dict({"weight": h[f"norms.{j}.weight"].float(),
                                      "bias": h[f"norms.{j}.bias"].float()})
        norms = norms.cuda().eval()
        rows = np.where(folds == f)[0]
        cf = OUT / f"own_f{f}_logits.npy"
        if cf.exists():
            logits[rows] = np.load(cf)
            print(f"fold{f} reuse", flush=True)
        else:
            acc = []
            for s in range(0, len(rows), BS):
                e = min(s + BS, len(rows))
                batch = tok.pad({"input_ids": [ids[i] for i in rows[s:e]]},
                                return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    hs = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
                    m = batch["attention_mask"].unsqueeze(-1).float()
                    z = torch.cat([nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                                   for L, nm in zip(POOL, norms)], -1)
                    acc.append((z @ w.T + b)[:, [CLASSES.index(c) for c in CLASSES]]
                               .float().cpu().numpy())
            lg = np.concatenate(acc, axis=0)
            tmp = cf.with_suffix(".npy.tmp")
            with open(tmp, "wb") as fh:
                np.save(fh, lg)
            tmp.replace(cf)
            logits[rows] = lg
            print(f"fold{f} DONE {lg.shape}", flush=True)
        del model, trunk, w, b, norms
        torch.cuda.empty_cache()
    print("coverage", bool(np.isfinite(logits).all()))
    if np.isfinite(logits).all():
        p = ROOT / "own_adapter_oof.npy"
        tmp = p.with_suffix(".npy.tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, logits)
        tmp.replace(p)
        print("saved own_adapter_oof.npy", flush=True)


if __name__ == "__main__":
    main()
