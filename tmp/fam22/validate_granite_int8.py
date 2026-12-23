#!/usr/bin/env python3
"""Validate granite frozen int8 extraction (v63 worker recipe) vs bf16 ref.
Rows 0..538 train, pool [3,6,9,11,17,23,29,34,40], maxlen 384.
bf16: sequential BS8 (exact extraction recipe). int8: manual per-output-
channel weight-only int8 (v62 QLinear), embed/norms fp16, token-budget
4096 length-sorted batches (worker recipe). Compares features + ridge
5-fold-ensemble normz logits (granite_ridge_deploy.npz). Run on X host
in fam21-granite root with base/ venv/ train.csv granite_ridge_deploy.npz."""
import json, os, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
POOL = [3, 6, 9, 11, 17, 23, 29, 34, 40]
N = 539
train = pd.read_csv("train.csv"); texts = train["text"].astype(str).tolist()[:N]
cfg = AutoConfig.from_pretrained("base", local_files_only=True); cfg.use_cache = False
tok = AutoTokenizer.from_pretrained("base", local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "right"
try:
    model = AutoModel.from_pretrained("base", config=cfg, dtype=torch.bfloat16,
                                      attn_implementation="sdpa", local_files_only=True)
except TypeError:
    model = AutoModel.from_pretrained("base", config=cfg, torch_dtype=torch.bfloat16,
                                      local_files_only=True)
model.to("cuda:0"); model.eval()
for p in model.parameters(): p.requires_grad = False
print("loaded", type(model).__name__, "layers", len(model.layers), flush=True)

def extract(batches):
    feats = np.zeros((N, len(POOL), 4096), dtype=np.float32)
    with torch.no_grad():
        for batch in batches:
            enc = tok([texts[j] for j in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=384, add_special_tokens=False).to("cuda:0")
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            m = enc["attention_mask"].unsqueeze(-1).to(hs[POOL[0]].dtype)
            for i, L in enumerate(POOL):
                feats[batch, i, :] = ((hs[L] * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()
    return feats

t0 = time.time()
ref = extract([list(range(s, min(s + 8, N))) for s in range(0, N, 8)])
print("bf16 done s", round(time.time() - t0), "peakGB",
      round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)

DT = torch.bfloat16 if os.environ.get("MODE") == "bf16" else torch.float16
class QLinear(torch.nn.Module):
    def __init__(self, lin, dt=None):
        super().__init__()
        self.dt = dt or DT
        w = lin.weight.detach().float()
        scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-8)
        self.register_buffer("q", torch.round(w / scale).clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale.to(self.dt))
        self.bias = lin.bias
    def forward(self, x):
        w = self.q.to(self.dt) * self.scale
        return F.linear(x.to(self.dt), w,
                        None if self.bias is None else self.bias.to(self.dt))

HYBRID = os.environ.get("MODE") in ("hybrid", "hybrid32")
LAST_DT = torch.float32 if os.environ.get("MODE") == "hybrid32" else torch.bfloat16
for li, layer in enumerate(model.layers):
    dt = LAST_DT if (HYBRID and li == len(model.layers) - 1) else None
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(layer.self_attn, proj, QLinear(getattr(layer.self_attn, proj), dt))
    for proj in ("gate_proj", "up_proj", "down_proj"):
        setattr(layer.mlp, proj, QLinear(getattr(layer.mlp, proj), dt))
model.embed_tokens.weight.data = model.embed_tokens.weight.data.to(DT)
for li, layer in enumerate(model.layers):
    dt = LAST_DT if (HYBRID and li == len(model.layers) - 1) else DT
    layer.input_layernorm.weight.data = layer.input_layernorm.weight.data.to(dt)
    layer.post_attention_layernorm.weight.data = layer.post_attention_layernorm.weight.data.to(dt)
model.norm.weight.data = model.norm.weight.data.to(LAST_DT if HYBRID else DT)
print("MODE", os.environ.get("MODE", "fp16"), flush=True)
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print("int8 memGB", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)

lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
order = sorted(range(N), key=lambda j: lens[j])
batches, cur, curmax = [], [], 0
for j in order:
    m = max(curmax, min(lens[j], 384))
    if cur and m * (len(cur) + 1) > 4096:
        batches.append(cur); cur, curmax = [j], min(lens[j], 384)
    else:
        cur.append(j); curmax = m
if cur: batches.append(cur)
t0 = time.time()
got = extract(batches)
print("int8 done s", round(time.time() - t0), "peakGB",
      round(torch.cuda.max_memory_allocated() / 1e9, 2), "batches", len(batches), flush=True)
for i,L in enumerate(POOL):
    g=got[:,i,:]; print(f"int8 layer {L} finite {np.isfinite(g).mean():.4f} maxabs {np.nanmax(np.abs(g)):.1f} refmax {np.abs(ref[:,i,:]).max():.1f}")
assert np.isfinite(got).all()
for i, L in enumerate(POOL):
    a, b = ref[:, i, :].ravel(), got[:, i, :].ravel()
    print(f"layer {L} feat corr {np.corrcoef(a, b)[0,1]:.6f} relerr {np.linalg.norm(a-b)/np.linalg.norm(a):.4f}")
d = np.load("granite_ridge_deploy.npz"); W, MU, SD = d["W"], d["mu"], d["sd"]
def normz(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
def ridge(feats):
    X = feats.reshape(N, -1).astype(np.float32)
    return np.mean([normz(((X - MU[f]) / SD[f]) @ W[f]) for f in range(5)], axis=0)
lr, lg = ridge(ref), ridge(got)
print("ridge normz corr", float(np.corrcoef(lr.ravel(), lg.ravel())[0, 1]),
      "argmax agree", float((lr.argmax(1) == lg.argmax(1)).mean()),
      "maxdiff", float(np.abs(lr - lg).max()))
print("VALIDATE_GRANITE_INT8_DONE")
