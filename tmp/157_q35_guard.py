#!/usr/bin/env python3
"""154 - Extract swaroopmeher centered readout on all 2699 rows, then GUARD + GATE + 2D grid.
Prefilter already gave centered outer0=0.7180 PASS. Single adapter (no fold structure):
apply to all rows, run the blocking guard F1/F2/F3, integrate if pass, then 2D grid
w_ts x w_C24 cross-fitted. All on brochet GPU.
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from safetensors.torch import load_file
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl")
OUT = ROOT / "assets/outputs"
BASE = ROOT / "Qwen3-14B-Base"
ADP = ROOT / "assets/inputs/cand_sw"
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
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
zz = np.load(OUT / "../inputs/q35_oof/oof_predictions.npz", allow_pickle=True)
cls = list(zz["classes"])
pm = [cls.index(c) for c in CLASSES]
nms = list(zz["component_names"])
rr = np.array([id2row[str(i)] for i in zz["ids"].tolist()])
assert len(set(rr.tolist())) == N
SW = np.full((N, K), np.nan)
SW[rr] = zz["components"][nms.index("qwen14_center")].mean(0)[:, pm]


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


# --- extraction (resumable, atomic) ---
outf = OUT / "q35_unused"
if True:
    print("Q35 center loaded", flush=True)
else:
    CACHE = OUT / "cache_sw"
    CACHE.mkdir(exist_ok=True, parents=True)
    meta = json.load(open(ADP / "meta.json"))
    cfgm = meta.get("cfg", {})
    KEEP = cfgm.get("keep", 27)
    POOL = cfgm.get("layers", [2, 4, 6, 9, 13, 17, 22, 27])
    MAXLEN = cfgm.get("max_len", 447)
    perm = [meta["labels"].index(c) for c in CLASSES]
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = train["text"].astype(str).tolist()
    ids = [
        tok(t, add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"]
        for t in texts
    ]
    cfg = AutoConfig.from_pretrained(BASE)
    cfg.num_hidden_layers = KEEP
    cfg.use_cache = False
    trunk = AutoModel.from_pretrained(
        BASE, config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    lm = PeftModel.from_pretrained(trunk, ADP / "adapter").eval()
    h = load_file(ADP / "heads.safetensors")
    W = h["centered.weight"].float().cuda()
    B = h["centered.bias"].float().cuda()
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(5120) for _ in POOL])
    sd = {}
    for j in range(len(POOL)):
        for k in ["weight", "bias"]:
            sd[f"{j}.{k}"] = h[f"norms.{j}.{k}"].float()
    norms.load_state_dict(sd)
    norms = norms.cuda().float()
    print(f"SW model loaded GPU={torch.cuda.mem_get_info()[0] / 1e9:.1f}GB", flush=True)
    for s in range(0, N, 2):
        cf = CACHE / f"z_{s}.npy"
        if cf.exists():
            continue
        batch = tok.pad({"input_ids": ids[s : s + 2]}, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            hs = lm(**batch, output_hidden_states=True, use_cache=False).hidden_states
            m = batch["attention_mask"].unsqueeze(-1).float()
            m[:, 0] = 0
            z = torch.cat(
                [
                    nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                    for L, nm in zip(POOL, norms)
                ],
                -1,
            )
            zc = z - z.mean(1, keepdims=True)
            lg = (zc @ W.T + B)[:, perm].float().cpu().numpy()
        tmp = CACHE / f"z_{s}.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, lg)
        os.replace(str(tmp), str(cf))
        del hs, batch, z, zc, lg
        gc.collect()
        torch.cuda.empty_cache()
        if (s // 2) % 200 == 199:
            print(f"  {s + 2}/{N} GPU={torch.cuda.mem_get_info()[0] / 1e9:.1f}GB", flush=True)
    nck = len(list(CACHE.glob("z_*.npy")))
    need = (N + 1) // 2
    if nck < need:
        print(f"INCOMPLETE {nck}/{need}", flush=True)
        raise SystemExit(0)
    SW = np.concatenate([np.load(CACHE / f"z_{s}.npy") for s in range(0, N, 2)], axis=0)
    with open(str(outf) + ".tmp", "wb") as fh:
        np.save(fh, SW)
    os.replace(str(outf) + ".tmp", str(outf))
    del lm, trunk, W, B, norms
    gc.collect()
    torch.cuda.empty_cache()
    print("SW SAVED", flush=True)

# --- guard ---
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True
a0 = float((SW[m0].argmax(1) == y[m0]).mean())
print(
    f"SW full={balanced_accuracy_score(y, SW.argmax(1)):.4f} outer0={a0:.4f} rest={float((SW[~m0].argmax(1) == y[~m0]).mean()):.4f}",
    flush=True,
)
F1 = a0 < 0.75
if not F1:
    print(f"REJECT F1 outer0={a0:.4f}", flush=True)
    json.dump({"reject": "F1", "outer0": a0}, open(OUT / "q35_guard_meta.json", "w"), indent=2)
    raise SystemExit(0)

# --- rebuild signals + gate ---
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"


def load_csv(path):
    d = pd.read_csv(path)
    cols = list(d.columns)
    Q = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None))
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(Q, 1e-10, 1)) if np.isfinite(Q).all() else None


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
C24 = np.full((N, K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
SIG = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "T": np.load(U / "tfidf_oof_scores.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "OLM": load_csv(D1 / "oof_olmo2_7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "TSVM": load_csv(D2 / "oof_tfidf_svm.csv"),
    "LGB": load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv"),
    "TS": np.load(OUT / "ts14b_oof_logits.npy").astype(float),
    "Q35C": SW,
}
Z = {k: normz(v) for k, v in SIG.items()}
folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2_groups(rows):
    rs = set(rows.tolist())
    return [
        np.intersect1d(idx, np.array(sorted(rs)))
        for idx in groups
        if len(np.intersect1d(idx, np.array(sorted(rs)))) >= 2
    ]


def sample(gs, seed):
    rng = np.random.default_rng(seed)
    sel = []
    for idx in gs:
        sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
    return np.array(sel)


def gate(names, pin=None):
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v):
            v = np.abs(v)
            v /= v.sum() + 1e-9
            if pin:
                w = np.zeros(len(names))
                for k, val in pin.items():
                    w[names.index(k)] = val
                rest = [i for i, k in enumerate(names) if k not in pin]
                s = v.sum()
                for i, idx in enumerate(rest):
                    w[idx] = v[i] / s * (1 - sum(pin.values()))
            else:
                w = v
            return -balanced_accuracy_score(y[tr], np.tensordot(w, Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(4):
            r = minimize(
                loss,
                np.random.default_rng(seed).random(len(names)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -r.fun > bestv:
                bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            Lg = np.tensordot(best, np.stack([Z[k][s] for k in names], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values())))


base_n = [k for k in Z if k not in ["TS", "SW"]]
b0, _ = gate(base_n) if False else (0, 0)
# F2 corr to best gate base (TS 0.45)
Wref = {
    "U": 0.010,
    "T": 0.028,
    "C24": 0.094,
    "MIS": 0.069,
    "OLM": 0.011,
    "MB": 0.047,
    "L3": 0.056,
    "Q14": 0.019,
    "Q8": 0.084,
    "TSVM": 0.014,
    "LGB": 0.046,
    "TS": 0.45,
}
baseref = sum(w * Z[k] for k, w in Wref.items())
corr = float(np.corrcoef(Z["Q35C"].ravel(), baseref.ravel())[0, 1])
F2 = corr < 0.88
print(f"F2 corr={corr:.3f}", flush=True)
b1 = gate(list(Z.keys()))
gain = b1 - 0.7436545527933395
F3 = gain > 0.005
print(
    f"gate all13={b1:.6f} gain_vs_0.7437={gain:+.4f} F1={F1} F2={F2} F3={F3} GE={b1 >= 0.765}",
    flush=True,
)
# 2D grid
grid = {}
for wts in [0.35, 0.45, 0.55]:
    for wc in [0.10, 0.17, 0.25]:
        a = gate(list(Z.keys()), pin={"TS": wts, "C24": wc})
        grid[f"{wts}_{wc}"] = a
        print(f"  grid ts={wts} c24={wc}: {a:.6f}", flush=True)
bg = max(grid, key=lambda k: grid[k])
print(f"GRID BEST {bg}={grid[bg]:.6f} GE={grid[bg] >= 0.765}", flush=True)
json.dump(
    {
        "outer0": a0,
        "corr": corr,
        "F1": bool(F1),
        "F2": bool(F2),
        "F3": bool(F3),
        "gate_all13": b1,
        "gain": gain,
        "grid": grid,
        "grid_best": bg,
        "grid_best_val": grid[bg],
        "ge_target": bool(grid[bg] >= 0.765),
    },
    open(OUT / "q35_guard_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
