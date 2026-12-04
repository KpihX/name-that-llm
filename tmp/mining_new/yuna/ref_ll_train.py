"""Token-likelihood features of the training passages under several small open models ("reference models").

Question: our Kimi-K3 features lifted the GLM likelihood head on many classes, not only kimi-k3.
Is that Kimi, or would any third language model do? Small models are fast enough for the scoring run.

For each model and each training passage: per-token log-prob of the true token, entropy of the
next-token distribution, E_p[logp^2] and the rank of the true token, reduced to the same 24 per-text
features as the public GLM features. Output: <tag>_features.csv and timing.json.
"""

import gc
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
DATA = next(
    p
    for p in ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"]
    if os.path.exists(p + "/train.csv")
)
OUT = "/kaggle/working"
MAX_TOK = 384
LIMIT = int(os.environ.get("REF_LIMIT", "0"))

configs = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
print("config.json found:", len(configs), flush=True)
for c in configs:
    print("  ", c, flush=True)


def model_dir(*parts):
    hits = [os.path.dirname(c) for c in configs if all(p in c.lower() for p in parts)]
    return hits[0] if hits else None


MODELS = [
    ("q35_2b", model_dir("qwen35_2b_base"), 8),
    ("q3_4b", model_dir("qwen-3", "4b-base"), 8),
    ("q3_8b", model_dir("qwen-3", "8b-base"), 4),
    ("llama8b", model_dir("llama-3-1-8b"), 4),
    ("gemma12b", model_dir("gemma-4-12b"), 2),
]


def one(lp, h, m2, rank, n_chars):
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "n_tok": n,
        "lp_mean": lp.mean(),
        "lp_std": lp.std(),
        "lp_q05": q[0],
        "lp_q10": q[1],
        "lp_q25": q[2],
        "lp_q50": q[3],
        "lp_q75": q[4],
        "lp_q90": q[5],
        "lp_min": lp.min(),
        "ent_mean": h.mean(),
        "ent_std": h.std(),
        "fdg": (lp + h).sum() / np.sqrt(var.sum()),
        "surprise_mean": (-lp - h).mean(),
        "z_mean": ((lp + h) / np.sqrt(var)).mean(),
        "logrank_mean": np.log1p(rank).mean(),
        "top1": (rank == 0).mean(),
        "top5": (rank < 5).mean(),
        "top20": (rank < 20).mean(),
        "rank_ge100": (rank >= 100).mean(),
        "lp_mean_first": lp[:half].mean(),
        "lp_mean_second": lp[half:].mean() if n > half else lp.mean(),
        "bpc": -lp.sum() / max(n_chars, 1) / np.log(2),
        "tok_per_char": n / max(n_chars, 1),
    }


@torch.no_grad()
def score(tag, path, bs, df):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, device_map="auto"
    ).eval()
    load_s = time.time() - t0
    texts = df.text.fillna("").astype(str).tolist()
    lead = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ids = [(lead + tok(t, add_special_tokens=False).input_ids)[:MAX_TOK] for t in texts]
    order = np.argsort([-len(x) for x in ids])
    rows = [None] * len(ids)
    t1 = time.time()
    dev = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    hdev = head.weight.device
    CH = 48  # positions per chunk through the output layer: keeps the vocab-sized tensors small
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        L = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, : len(ids[i])] = torch.tensor(ids[i])
            att[r, : len(ids[i])] = 1
        hid = model.base_model(input_ids=x.to(dev), attention_mask=att.to(dev)).last_hidden_state[
            :, :-1
        ]
        tgt = x[:, 1:].to(hdev)
        parts = []
        for a in range(0, L - 1, CH):
            logp = torch.log_softmax(head(hid[:, a : a + CH].to(hdev)).float(), dim=-1)
            lp = logp.gather(-1, tgt[:, a : a + CH, None])[..., 0]
            rank = (logp > lp[..., None]).sum(-1)
            p = logp.exp()
            p.mul_(logp)  # p * logp
            h = -p.sum(-1)
            p.mul_(logp)  # p * logp^2
            m2 = p.sum(-1)
            parts.append((lp.cpu(), h.cpu(), m2.cpu(), rank.cpu()))
            del logp, p
        lp, h, m2, rank = [torch.cat([q[j] for q in parts], dim=1).numpy() for j in range(4)]
        lp, h, m2 = lp.astype(np.float64), h.astype(np.float64), m2.astype(np.float64)
        for r, i in enumerate(idx):
            n = len(ids[i]) - 1
            if n < 1:
                rows[i] = one(np.zeros(1), np.zeros(1), np.ones(1), np.zeros(1), len(texts[i]))
            else:
                rows[i] = one(lp[r, :n], h[r, :n], m2[r, :n], rank[r, :n], len(texts[i]))
        del hid
    run_s = time.time() - t1
    f = pd.DataFrame(rows)
    f.insert(0, "id", df.id.astype(str).values)
    f["model"] = df.model.values
    f.to_csv(f"{OUT}/{tag}_features.csv", index=False)
    n_tok = int(sum(len(x) for x in ids))
    vocab = int(head.weight.shape[0])
    del model, head
    return {
        "tag": tag,
        "path": path,
        "rows": len(df),
        "tokens": n_tok,
        "load_s": round(load_s, 1),
        "run_s": round(run_s, 1),
        "rows_per_s": round(len(df) / run_s, 2),
        "bs": bs,
        "vocab": vocab,
    }


df = pd.read_csv(DATA + "/train.csv", dtype={"id": str})
if LIMIT:
    df = df.head(LIMIT)
print("rows", len(df), "gpus", torch.cuda.device_count(), flush=True)
timing = []
for tag, path, bs in MODELS:
    if path is None:
        print("SKIP (not attached):", tag, flush=True)
        timing.append({"tag": tag, "error": "not attached"})
        continue
    try:
        r = score(tag, path, bs, df)
        print("DONE", json.dumps(r), flush=True)
        timing.append(r)
    except Exception as e:  # keep going: one model failing must not lose the others
        print("FAIL", tag, repr(e)[:500], flush=True)
        timing.append({"tag": tag, "error": repr(e)[:500]})
    gc.collect()  # outside the except block, so the failed model is really released
    torch.cuda.empty_cache()
    json.dump(timing, open(f"{OUT}/timing.json", "w"), indent=1)
print("REF_LL_DONE total_s", round(time.time() - T0), flush=True)
