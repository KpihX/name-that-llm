#!/usr/bin/env python3
"""245 - Build plain + LOO-centered OOF variants for the 10 alignment-confirmed
halley models and sweep nested prompt-disjoint k2. heads.pt exposes both plain and
centered heads; the 166 builder supports LOO centering. All built with fold-specific
heads -> prompt-disjoint by construction.

Run: .venv/bin/python tmp/245_halley_variants_sweep.py
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "tmp/231_final_inference.py").read_text()
ns = {"__file__": str((ROOT / "tmp/231_final_inference.py").resolve())}
exec(compile(src.split("# --- FINAL reproducible")[0], "inline", "exec"), ns)
g, y, N = ns["g"], ns["y"], ns["N"]
id2row, normz, HALLEY, CLASSES = ns["id2row"], ns["normz"], ns["HALLEY"], ns["CLASSES"]

R = ROOT / "assets/inputs/halley_rebuild"
models = sorted(p.name.replace("halley_", "") for p in R.glob("halley_*") if p.is_dir())


def centered(F, groups, W, b, loo):
    Fc = np.zeros(F.shape, np.float32)
    for gg in np.unique(groups):
        m = groups == gg
        n = int(m.sum())
        sc = (n / (n - 1)) if (loo and n > 1) else 1.0
        Fc[m] = (F[m] - F[m].mean(0)) * sc
    return log_softmax(Fc @ W.T + b, axis=1)


variants, f1 = {}, {}
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
for m in models:
    D = R / f"halley_{m}"
    outs = {k: np.full((N, 18), np.nan, np.float32) for k in ("plain", "group", "loo")}
    for k in range(5):
        F = np.load(D / ("val_feats.npy" if k == 0 else f"fold{k}_val_feats.npy")).astype(
            np.float32
        )
        idx = np.load(D / ("val_idx.npy" if k == 0 else f"fold{k}_val_idx.npy")).astype(int)
        h = torch.load(
            D / ("heads.pt" if k == 0 else f"fold{k}_heads.pt"),
            map_location="cpu",
            weights_only=True,
        )
        Wp, bp = (
            h["plain.weight"].numpy().astype(np.float32),
            h["plain.bias"].numpy().astype(np.float32),
        )
        Wc, bc = (
            h["centered.weight"].numpy().astype(np.float32),
            h["centered.bias"].numpy().astype(np.float32),
        )
        gg = g[idx]
        outs["plain"][idx] = np.exp(log_softmax(F @ Wp.T + bp, axis=1))
        outs["group"][idx] = np.exp(centered(F, gg, Wc, bc, False))
        outs["loo"][idx] = np.exp(centered(F, gg, Wc, bc, True))
    for v, A in outs.items():
        assert np.isfinite(A).all()
        A = A[:, [HALLEY.index(c) for c in CLASSES]]
        variants[f"{m}__{v}"] = normz(np.log(np.clip(A, 1e-12, 1)))
        f1[f"{m}__{v}"] = float((A[o0].argmax(1) == y[o0]).mean())
    print(
        f"{m:16s} plain={f1[f'{m}__plain']:.4f} group={f1[f'{m}__group']:.4f} loo={f1[f'{m}__loo']:.4f}",
        flush=True,
    )

fails = [k for k, v in f1.items() if v >= 0.75]
print("F1_FAIL:", fails, flush=True)
json.dump(f1, open(ROOT / "assets/outputs/halley_variants_f1_guard.json", "w"), indent=2)

# nested prompt-disjoint k2 on base12 + confirmed variants
baseZ = {k: normz(v) for k, v in ns["BASE"].items()}
base = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
outer_rows, outer_prompts = {}, {}
for s in range(5):
    zz = np.load(base / f"outer{s}/validation_features.npz", allow_pickle=True)
    rows = np.array([id2row[i] for i in zz["ids"].tolist()])
    outer_rows[s] = rows
    outer_prompts[s] = set(g[rows].tolist())
OFF = list(range(1600, 8000, 16))


def k2(L, yloc, rows):
    pr = {p: np.where(g[rows] == p)[0] for p in dict.fromkeys(g[rows].tolist())}
    accs = []
    for off in OFF:
        pick = []
        for p, ix in pr.items():
            if len(ix) >= 2:
                pick.extend(
                    np.random.default_rng(off + len(pick))
                    .choice(ix, min(2, len(ix)), replace=False)
                    .tolist()
                )
        pick = np.array(pick)
        accs.append(float(balanced_accuracy_score(yloc[pick], L[pick].argmax(1))))
    return float(np.mean(accs))


def run(keys, tag):
    X = np.concatenate([baseZ[k] for k in baseZ] + [variants[k] for k in keys], axis=1)
    v = []
    for s in range(5):
        te = outer_rows[s]
        hold = outer_prompts[s]
        tr = np.array([i for i in range(N) if g[i] not in hold])
        m = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            learning_rate=0.1,
            min_samples_leaf=60,
            early_stopping=False,
            random_state=0,
        )
        m.fit(X[tr], y[tr])
        L = np.log(np.clip(m.predict_proba(X[te]), 1e-12, 1))
        v.append(k2(L, y[te], te))
    v = np.array(v)
    print(
        f"{tag:26s} n={len(keys):2d} mean={v.mean():.6f} min={v.min():.6f} npass={int((v >= 0.765).sum())}/5 folds={[round(float(x), 4) for x in v]}",
        flush=True,
    )
    return {
        "tag": tag,
        "n": len(keys),
        "mean": float(v.mean()),
        "min": float(v.min()),
        "npass": int((v >= 0.765).sum()),
        "folds": [float(x) for x in v],
    }


allv = [k for k in variants if k not in fails]
grp = [k for k in allv if k.endswith("__group")]
res = [
    run(grp, "base12+group10"),
    run(allv, "base12+all_variants"),
    run([k for k in allv if not k.endswith("__plain")], "base12+centered(grp+loo)"),
]
np.savez_compressed(
    ROOT / "assets/outputs/halley_variants_signals.npz",
    **{k: variants[k].astype(np.float32) for k in allv},
)
json.dump(
    {
        "f1_guard": f1,
        "fails": fails,
        "results": res,
        "GE_TARGET": any(r["mean"] >= 0.765 for r in res),
        "submission": "NONE",
    },
    open(ROOT / "assets/outputs/halley_variants_sweep_meta.json", "w"),
    indent=2,
)
print("saved; GE_TARGET=", any(r["mean"] >= 0.765 for r in res), flush=True)
