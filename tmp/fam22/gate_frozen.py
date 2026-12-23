#!/usr/bin/env python3
"""Gate piste G (2026-12-22, pre-declared before any result) — frozen-backbone
features (mistral/granite/phi/smollm, mean-pooled 9 layers, all train rows),
ridge readout fold-held on folds2. PRIMARY per arm: concat-pool ridge
(alpha=30 fixed, class-balanced, per-fold standardisation), blend cross-fit
k2 fresh48 base 70000 must pass BOTH bases: delta >= +0.005 and >=4/5 folds
positive vs deployed proxy AND vs exp2 cell (same dual gate as piste F).
Secondary/exploratory: single layer pool[5], prompt-group-centred concat
(centring uses prompt_id groups — deployability NOT proven, never a candidate
on its own), 4-arm ensemble mean normz of concat signals.
CPU numpy on X machine. Layout: train.csv folds2.npy outputs/*.npy
frozen/<arm>_frozen_features.npy. Args: arm [...]"""
import csv, json, sys
import numpy as np

CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
ARMS = sys.argv[1:]
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows])
prompts = [r["prompt_id"] for r in rows]
folds = np.load("folds2.npy"); assert folds.shape == (2699,) and len(rows) == 2699
ALPHA = 30.0

def ba(yy, pred):
    return float(np.mean([(pred[yy == c] == c).mean() for c in range(18) if (yy == c).any()]))
def normz(x):
    x = x.astype(np.float64)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

def ridge_oof(X):
    """Fold-held ridge (dual form), class-balanced sample weights."""
    oof = np.zeros((2699, 18))
    Y = np.eye(18)[y]
    for f in range(5):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        cnt = np.bincount(y[tr], minlength=18).astype(np.float64)
        w = 1.0 / cnt[y[tr]]; w *= len(w) / w.sum()
        sw = np.sqrt(w)
        A = Xtr * sw[:, None]; B = Y[tr] * sw[:, None]
        K = A @ A.T
        coef = np.linalg.solve(K + ALPHA * np.eye(len(A)), B)
        oof[te] = (Xte @ A.T) @ coef
    assert np.isfinite(oof).all()
    return oof

def centred(X):
    Xc = X.copy(); groups = {}
    for i, p in enumerate(prompts): groups.setdefault(p, []).append(i)
    for idx in groups.values():
        Xc[idx] = X[idx] - X[idx].mean(0)
    return Xc

def load(n): return np.load(f"outputs/{n}").astype(np.float64)
bb = [(load("q14v5_honest_oof.npy"), 3), (load("q8v5_honest_oof.npy"), 2),
      (load("ll8v5_honest_oof.npy"), 1), (load("modernbert_large_oof.npy"), 1)]
backbones = sum(w * normz(x) for x, w in bb) / 7.0
fam, glm = normz(load("466_fam_fmarg_deploy_oof.npy")), normz(load("glm_marginal_0.50_oof.npy"))
proxy = backbones + 0.02671 * fam + 0.07963 * glm
proxy_exp2 = backbones + 0.05 * fam + 0.16 * glm

def k2_samples(f, nseeds=48, base=70000):
    groups = {}
    for r in np.where(folds == f)[0]: groups.setdefault(prompts[r], []).append(r)
    gl = [np.array(v) for v in groups.values() if len(v) >= 2]
    return [np.concatenate([np.random.default_rng(base + s).choice(g, 2, replace=False)
                             for g in gl]) for s in range(nseeds)]
samples = [k2_samples(f) for f in range(5)]
def eval_scores(S):
    pf = [float(np.mean([ba(y[s], S[s].argmax(1)) for s in samples[f]])) for f in range(5)]
    return pf, float(np.mean(pf))

GRID = [0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40]
res = {"criterion_primary": "per arm concat ridge a30 crossfit dK2>=+0.005 and >=4/5 vs proxy AND vs exp2, k2 base70000",
       "arms": ARMS, "signals": {}}
proxy_pf, proxy_k2 = eval_scores(proxy)
exp2_pf, exp2_k2 = eval_scores(proxy_exp2)
res["proxy"] = {"k2": proxy_k2, "k2_per_fold": proxy_pf, "grouped_BA": ba(y, proxy.argmax(1))}
res["proxy_exp2cell"] = {"k2": exp2_k2, "delta_vs_proxy": exp2_k2 - proxy_k2}

def evaluate(name, sig):
    rz = normz(sig); pred = sig.argmax(1)
    entry = {"grouped_BA": ba(y, pred),
             "per_fold_BA": [ba(y[folds == f], pred[folds == f]) for f in range(5)]}
    _, entry["k2_alone"] = eval_scores(rz)
    for label, base, base_pf, base_k2 in [("vs_proxy", proxy, proxy_pf, proxy_k2),
                                          ("vs_exp2cell", proxy_exp2, exp2_pf, exp2_k2)]:
        chosen, held = [], []
        for f in range(5):
            best = max(GRID, key=lambda w: ba(y[folds != f], (base + w * rz)[folds != f].argmax(1)))
            chosen.append(best)
            held.append(float(np.mean([ba(y[s], (base + best * rz)[s].argmax(1)) for s in samples[f]])))
        entry[label] = {"chosen_w": chosen, "k2": float(np.mean(held)),
                        "delta": float(np.mean(held) - base_k2),
                        "per_fold_delta": [held[f] - base_pf[f] for f in range(5)],
                        "folds_positive": int(sum(1 for f in range(5) if held[f] > base_pf[f]))}
    entry["dual_pass"] = all(entry[k]["delta"] >= 0.005 and entry[k]["folds_positive"] >= 4
                             for k in ("vs_proxy", "vs_exp2cell"))
    res["signals"][name] = entry
    np.save(f"frozen_{name}_oof.npy", sig.astype(np.float32))
    print(name, "BA", round(entry["grouped_BA"], 4),
          "vsProxy d", round(entry["vs_proxy"]["delta"], 4), entry["vs_proxy"]["folds_positive"], "/5",
          "vsExp2 d", round(entry["vs_exp2cell"]["delta"], 4), entry["vs_exp2cell"]["folds_positive"], "/5",
          "dual", entry["dual_pass"], flush=True)
    return rz

rzs = []
for arm in ARMS:
    F = np.load(f"frozen/{arm}_frozen_features.npy").astype(np.float32)
    assert F.shape[0] == 2699 and F.ndim == 3, (arm, F.shape)
    X = F.reshape(2699, -1)
    rzs.append(evaluate(f"{arm}_concat", ridge_oof(X)))
    evaluate(f"{arm}_layer5", ridge_oof(F[:, 5, :]))
    evaluate(f"{arm}_centred", ridge_oof(centred(X)))
if len(rzs) > 1:
    evaluate("ens_all_concat", np.mean(rzs, axis=0))
res["PRIMARY_PASS_ARMS"] = [a for a in ARMS if res["signals"][f"{a}_concat"]["dual_pass"]]
json.dump(res, open("gate_frozen_results.json", "w"), indent=1)
print("PRIMARY_PASS_ARMS", res["PRIMARY_PASS_ARMS"])
