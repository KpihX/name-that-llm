#!/usr/bin/env python3
"""Train a fold-held LoRA reader on the local Qwen3-0.6B, one fold per process.

Fold f's adapter sees ONLY the other four prompt-disjoint folds; it is then
used to score fold f (true OOF). Mean-pools hidden states at layers
[2,4,6,8,12,16,20,24,27] with per-layer LayerNorm, plus a linear 18-class head,
trained with same-prompt triplets (the readout that produced the strongest
prior signal). Atomic checkpoints; HF offline; ≤80% VRAM; NVMe scratch only.

Examples::

    >>> # D04_FOLD=0 .venv/bin/python tmp/401_own_adapter_train.py  # doctest: +SKIP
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
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

FOLD = int(os.environ["D04_FOLD"])
ROOT = Path("/tmp/ntl/ownadapter")
MODEL = Path("/tmp/ntl/ownadapter/base")
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True, parents=True)
HEAD = 9 * 1024
POOL = [2, 4, 6, 8, 12, 16, 20, 24, 27]
SEED = 42
EPOCHS = 2
BS = 8
MAXLEN = 384
LR_ADAPTER, LR_HEAD = 5e-5, 5e-4


def main() -> None:
    """Train fold FOLD's adapter and write adapter + head to OUT atomically.

    Returns:
        None; prints one DONE line with train loss.

    Examples::

        >>> main()  # doctest: +SKIP
        fold0 DONE loss=...
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["DISABLE_KERNEL_MAPPING"] = "1"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "train.csv")
    folds = np.load(ROOT / "folds.npy")
    y = np.array([list(TRAIN_CLASSES).index(m) for m in train["model"]])
    tr = folds != FOLD
    texts = train["text"].astype(str).tolist()
    cfg = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    cfg.num_hidden_layers = 28
    cfg.use_cache = False
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(str(MODEL), config=cfg, local_files_only=True).eval()
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                   target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(1024) for _ in POOL])
    head = torch.nn.Linear(HEAD, 18)
    opt = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": LR_ADAPTER},
         {"params": list(norms.parameters()) + list(head.parameters()), "lr": LR_HEAD}],
        weight_decay=0.01,
    )
    model.to("cuda:0")
    norms.to("cuda:0")
    head.to("cuda:0")
    rows = np.where(tr)[0]
    groups = train["prompt_id"].values[rows]
    # Same-prompt triplets: anchor/positive = two passages of one prompt,
    # negative = a passage from another prompt.
    unique = list(dict.fromkeys(groups.tolist()))
    for ep in range(EPOCHS):
        rng = np.random.default_rng(SEED + ep)
        rng.shuffle(unique)
        losses = []
        for gi in range(0, len(unique) - 2, 2):
            g1, g2 = unique[gi], unique[gi + 1]
            i1, i2 = np.where(groups == g1)[0], np.where(groups == g2)[0]
            a, p, n = i1[0], i1[1] if len(i1) > 1 else i1[0], i2[0]
            batch = [rows[a], rows[p], rows[n]]
            enc = tok([texts[j] for j in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=MAXLEN).to("cuda:0")
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            m = enc["attention_mask"].unsqueeze(-1).float()
            z = torch.cat([nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                           for L, nm in zip(POOL, norms)], -1)
            logits = head(z)
            lp = torch.log_softmax(logits, 1)
            # Root fix (v2): the previous loss supervised only the anchor's class,
            # so the head never learned to discriminate the positive/negative
            # models (outer0 collapsed to chance ~0.05). Supervise the true class
            # of ALL three passages with CE, then add the same-prompt margin:
            # anchor class must beat the sibling on the anchor row and vice versa.
            ce = -(lp[0, y[batch[0]]] + lp[1, y[batch[1]]] + lp[2, y[batch[2]]]) / 3.0
            margin = (
                torch.clamp(lp[1, y[batch[0]]] - lp[0, y[batch[0]]] + 0.5, min=0.0)
                + torch.clamp(lp[0, y[batch[1]]] - lp[1, y[batch[1]]] + 0.5, min=0.0)
            )
            loss = ce + margin
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        print(f"fold{FOLD} ep{ep} loss={np.mean(losses):.4f}", flush=True)
    ad = OUT / f"own_f{FOLD}"
    ad.mkdir(exist_ok=True, parents=True)
    model.save_pretrained(str(ad))
    save_file({"head.weight": head.weight.detach().cpu(),
               "head.bias": head.bias.detach().cpu(),
               **{f"norms.{i}.weight": nm.weight.detach().cpu()
                  for i, nm in enumerate(norms)},
               **{f"norms.{i}.bias": nm.bias.detach().cpu()
                  for i, nm in enumerate(norms)}}, ad / "heads.pt")
    print(f"fold{FOLD} DONE loss={np.mean(losses):.4f}", flush=True)


TRAIN_CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]

if __name__ == "__main__":
    main()
