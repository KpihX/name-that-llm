#!/usr/bin/env python3
"""Piste G 2026-12-22: frozen-backbone feature extraction, all 2699 train rows.
No LoRA, no training. Mean-pooled hidden states at POOL_CSV layers, raw (no
trainable LayerNorm), saved fp16 per layer. Env: ARM, POOL_CSV, READER_ROOT
(staged fam21-<arm> root with base/ + venv/ + train.csv), OUTDIR.
Output: {OUTDIR}/{ARM}_frozen_features.npy (2699, len(POOL), hidden) fp16
        {OUTDIR}/{ARM}_frozen_meta.json"""
import json, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
import numpy as np, pandas as pd, torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
ROOT = Path(os.environ.get("READER_ROOT", "/tmp/ntl/fam21"))
BASE = ROOT / "base"
ARM = os.environ.get("ARM", "frozen")
MAXLEN = int(os.environ.get("MAXLEN", "384")); BS = int(os.environ.get("BS", "16"))
POOL = [int(x) for x in os.environ["POOL_CSV"].split(",")]
train = pd.read_csv(ROOT / "train.csv")
assert len(train) == 2699, len(train)
texts = train["text"].astype(str).tolist()
OUT = ROOT / os.environ.get("OUTDIR", "out22"); OUT.mkdir(parents=True, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(0.80, 0)
cfg = AutoConfig.from_pretrained(str(BASE), local_files_only=True)
HIDDEN = int(cfg.hidden_size); NLAYERS = int(cfg.num_hidden_layers)
assert max(POOL) <= NLAYERS, (POOL, NLAYERS)
cfg.use_cache = False
tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "right"
kw = dict(config=cfg, local_files_only=True, attn_implementation="sdpa")
try: model = AutoModel.from_pretrained(str(BASE), dtype=torch.bfloat16, **kw)
except TypeError: model = AutoModel.from_pretrained(str(BASE), torch_dtype=torch.bfloat16, **kw)
model.to("cuda:0"); model.eval()
for p in model.parameters(): p.requires_grad = False
print(f"frozen {ARM} hidden={HIDDEN} layers={NLAYERS} pool={POOL} bs={BS} maxlen={MAXLEN}", flush=True)
feats = np.zeros((2699, len(POOL), HIDDEN), dtype=np.float16)
with torch.no_grad():
    for s in range(0, 2699, BS):
        batch = list(range(s, min(s + BS, 2699)))
        enc = tok([texts[j] for j in batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAXLEN, add_special_tokens=False).to("cuda:0")
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        m = enc["attention_mask"].unsqueeze(-1).to(hs[POOL[0]].dtype)
        for i, L in enumerate(POOL):
            pooled = ((hs[L] * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()
            feats[batch, i, :] = pooled.astype(np.float16)
        if s == 0:
            print(f"STEP0_OK peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                  f"feat_norm={float(np.linalg.norm(feats[0].astype(np.float32))):.2f}", flush=True)
        if (s // BS) % 20 == 0:
            print(f"row {s}/2699 peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
assert np.isfinite(feats.astype(np.float32)).all()
np.save(OUT / f"{ARM}_frozen_features.npy", feats)
json.dump({"arm": ARM, "pool": POOL, "hidden": HIDDEN, "layers": NLAYERS,
           "maxlen": MAXLEN, "bs": BS, "rows": 2699, "frozen": True,
           "pooling": "mean", "dtype": "float16"},
          open(OUT / f"{ARM}_frozen_meta.json", "w"), indent=1)
print(f"{ARM} frozen DONE shape={feats.shape}", flush=True)
