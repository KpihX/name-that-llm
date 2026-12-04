"""GPU kernel: true out-of-fold predictions of the base notebook's three 5-fold L24 LoRA readers
(q14v5, q8v5, ll8v5 from dhruvtibarewal/nlm-l24-adapters-v5) on the official train.csv.

Each fold adapter is run on ALL 2,699 train rows. The held-out fold of every prompt is recovered
offline (the fold whose adapter fits that prompt worst), which yields honest OOF matrices for the
readers that carry most of the Stage-1 weight. Mirrors `l24_predict` of the base notebook (plain head).
Output: /kaggle/working/oof_dump_<name>.npz  with  lp (5, n, 18) float32, ids, labels.
"""

import gc
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:6.0f}s]", *x, flush=True)


LABELS = [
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
LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]
DATA = next(
    p
    for p in ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"]
    if os.path.exists(p + "/train.csv")
)
train = pd.read_csv(DATA + "/train.csv")
y = train.model.map({l: i for i, l in enumerate(LABELS)}).values
texts = train.text.fillna("").tolist()
log("train", train.shape, "gpus", torch.cuda.device_count())

# ---- locate assets (tolerant of both mount layouts)
CFGS = glob.glob("/kaggle/input/**/config.json", recursive=True)
log("config.json files:", CFGS)


def model_dir(*must, avoid=()):
    hits = [
        os.path.dirname(p)
        for p in CFGS
        if all(m in p.lower() for m in must)
        and not any(a in p.lower() for a in avoid)
        and glob.glob(os.path.join(os.path.dirname(p), "*.safetensors"))
    ]
    assert hits, (must, CFGS)
    return sorted(hits, key=len)[0]


def adapter_dir(name):
    hits = glob.glob(f"/kaggle/input/**/{name}/heads.pt", recursive=True)
    assert hits, name
    return os.path.dirname(hits[0])


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def run(spec):
    path = model_dir(*spec["must"], avoid=spec.get("avoid", ()))
    log(spec["name"], "base", path)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(path)
    tc = cfg.text_config if hasattr(cfg, "text_config") else cfg
    tc.num_hidden_layers = spec["keep"]
    tc.use_cache = False
    if getattr(tc, "layer_types", None) is not None:
        tc.layer_types = tc.layer_types[: spec["keep"]]
    try:
        m = AutoModel.from_pretrained(
            path, config=cfg, dtype=torch.float16, device_map="auto"
        ).eval()
    except TypeError:
        m = AutoModel.from_pretrained(
            path, config=cfg, torch_dtype=torch.float16, device_map="auto"
        ).eval()
    mods = dict(m.named_modules())
    enc = tok(texts, truncation=True, max_length=spec["max_len"])["input_ids"]
    order = np.argsort([len(x) for x in enc])
    bs = spec["bs"]
    batches = [order[i : i + bs] for i in range(0, len(order), bs)]
    first = next(m.parameters()).device
    log(spec["name"], "loaded; tokens/row mean", round(float(np.mean([len(x) for x in enc])), 1))

    def feats(b, norms, check=True):
        width = max(len(enc[j]) for j in b)
        ids = torch.full((len(b), width), tok.pad_token_id)
        att = torch.zeros((len(b), width), dtype=torch.long)
        for r, j in enumerate(b):
            ids[r, : len(enc[j])] = torch.tensor(enc[j])
            att[r, : len(enc[j])] = 1
        with torch.no_grad():
            hs = m(
                input_ids=ids.to(first),
                attention_mask=att.to(first),
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states
            if check and not all(torch.isfinite(hs[l]).all() for l in LAYERS):
                return None
            mask = att.unsqueeze(-1).float()
            mask[:, 0] = 0
            mg = {d_: mask.to(d_) for d_ in {hs[l].device for l in LAYERS}}
            return (
                torch.cat(
                    [
                        nm(
                            (
                                (hs[l].float() * mg[hs[l].device]).sum(1) / mg[hs[l].device].sum(1)
                            ).cpu()
                        )
                        for l, nm in zip(LAYERS, norms)
                    ],
                    -1,
                )
                .detach()
                .numpy()
            )

    out = np.zeros((5, len(texts), 18), np.float32)
    for k in range(5):
        ad = adapter_dir(f"{spec['name']}_f{k}")
        adp = (
            os.path.join(ad, "adapter")
            if os.path.exists(os.path.join(ad, "adapter", "adapter_config.json"))
            else ad
        )
        acfg = json.load(open(os.path.join(adp, "adapter_config.json")))
        scale = acfg["lora_alpha"] / acfg["r"]
        sd = load_file(os.path.join(adp, "adapter_model.safetensors"))
        deltas = []
        for key, v in sd.items():
            if ".lora_A." not in key:
                continue
            name = key.replace("base_model.model.", "", 1).split(".lora_A.")[0]
            if name not in mods and ("model." + name) in mods:
                name = "model." + name
            B = sd[key.replace(".lora_A.", ".lora_B.")]
            W = mods[name].weight
            with torch.no_grad():
                W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(
                    W.dtype
                )
            deltas.append((W, B, v))
        assert deltas, "no LoRA tensors matched"
        H = torch.load(os.path.join(ad, "heads.pt"), map_location="cpu")
        if os.path.exists(os.path.join(ad, "meta.json")):
            lab = json.load(open(os.path.join(ad, "meta.json")))["labels"]
            perm = [lab.index(l) for l in LABELS]
            for p_ in ("plain", "centered"):
                H[f"{p_}.weight"] = H[f"{p_}.weight"][perm]
                H[f"{p_}.bias"] = H[f"{p_}.bias"][perm]
        hid = H["norms.0.weight"].shape[0]
        norms = [torch.nn.LayerNorm(hid) for _ in LAYERS]
        for i, nm in enumerate(norms):
            nm.load_state_dict(
                {"weight": H[f"norms.{i}.weight"].float(), "bias": H[f"norms.{i}.bias"].float()}
            )
        Z = np.zeros((len(texts), hid * len(LAYERS)), np.float32)
        ovf = 0
        for b in batches:
            r = feats(b, norms)
            if r is None:
                m.to(torch.bfloat16)
                r = feats(b, norms, check=False)
                m.to(torch.float16)
                ovf += 1
            Z[b] = r
        with torch.no_grad():
            for W, B, A_ in deltas:
                W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(
                    W.dtype
                )
        lp = lsm(Z @ H["plain.weight"].float().numpy().T + H["plain.bias"].float().numpy())
        out[k] = lp
        log(
            f"  {spec['name']} fold-adapter {k}: acc on all train rows {(lp.argmax(1) == y).mean():.4f} (bf16 redo {ovf})"
        )
        np.savez_compressed(
            f"/kaggle/working/oof_dump_{spec['name']}.npz",
            lp=out,
            ids=train.id.astype(str).values.astype("U"),
            labels=np.array(LABELS),
            folds_done=k + 1,
        )
        del sd, deltas
        gc.collect()
        torch.cuda.empty_cache()
    del m, mods
    gc.collect()
    torch.cuda.empty_cache()

    # fold-recovery sanity print: per prompt, the adapter with the lowest true-label log-lik is the held-out one
    ll = out[:, np.arange(len(y)), y]  # (5, n)
    g = train.groupby("prompt_id").indices
    worst = {p: int(ll[:, ix].mean(1).argmin()) for p, ix in g.items()}
    gap = np.mean(
        [np.sort(ll[:, ix].mean(1))[1] - np.sort(ll[:, ix].mean(1))[0] for ix in g.values()]
    )
    fold = train.prompt_id.map(worst).values
    oof = out[fold, np.arange(len(y))]
    rec = np.mean([(oof[y == c].argmax(1) == c).mean() for c in range(18)])
    log(
        f"{spec['name']}: recovered fold sizes {np.bincount(list(worst.values()), minlength=5).tolist()}, "
        f"mean gap to 2nd-worst {gap:.3f}, recovered-OOF balanced acc {rec:.4f}"
    )


SPECS = [
    dict(
        name="q8v5", must=("qwen-3/", "8b-base"), avoid=("embedding",), keep=24, bs=16, max_len=384
    ),
    dict(name="ll8v5", must=("llama-3-1-8b-base",), keep=24, bs=16, max_len=384),
    dict(
        name="q14v5", must=("qwen-3/", "14b-base"), avoid=("embedding",), keep=27, bs=8, max_len=384
    ),
]
for spec in SPECS:
    if time.time() - T0 > 3.0 * 3600:
        log("time budget reached, skipping", spec["name"])
        continue
    try:
        run(spec)
    except Exception as e:
        import traceback

        traceback.print_exc()
        log("FAILED", spec["name"], repr(e))
        gc.collect()
        torch.cuda.empty_cache()
log("done")
