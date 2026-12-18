#!/usr/bin/env python3
"""Gate/blend reader v3 (2026-12-17) — CPU, numpy only, run on X machine.
Assembles per-arm OOF logits (reader-v3-out, 4 arms x 5 folds), epoch variants, ensembles,
blend cross-fit vs deployable proxy (backbones 3/2/1/1 + FAM/GLM deployed),
joint FAM/GLM/reader cross-fit. Criterion pre-declared: cross-fit dK2 >= +0.005
and >=4/5 folds positive. k2: fresh48 base 8000, shared draws (reader8b_eval protocol).
Layout (cwd): train.csv folds.npy reader-v3-out/ outputs/*.npy
PRIMARY verdict pre-declared: ens3v3_last (q14b+llama+seed123, ep3) crossfit; others exploratory.
"""
import csv, json, os
import numpy as np

CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows])
prompts = [r["prompt_id"] for r in rows]
folds = np.load("folds.npy"); assert folds.shape == (2699,) and len(rows) == 2699

def ba(yy, pred):
    return float(np.mean([(pred[yy == c] == c).mean() for c in range(18) if (yy == c).any()]))
def normz(x):
    x = x.astype(np.float64)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

FOLD_DIRS = {"q14b": ["nandou","ombrette","nandou","anguille","perdrix"],
             "llama": ["carrelet","murene","barbeau","silure","lieu"],
             "seed123": ["raie","barbue","thon","raie","labre"],
             "qmlp": ["traquet","jabiru","gelinotte","loriol","urabu"]}
ARMS = {a: a for a in FOLD_DIRS}

def assemble(prefix, epoch_sel):
    """epoch_sel: 'last', 'last2' (mean normz last2), 'ep2', 'all' (mean normz all)."""
    oof = np.zeros((2699, 18)); seen = np.zeros(2699, bool)
    for f in range(5):
        meta = json.load(open(f"reader-v3-out/{FOLD_DIRS[prefix][f]}/{prefix}_f{f}_meta.json"))
        idx = np.array(meta["rows"]); nep = len(meta["hist"])
        assert meta["classes"] == CLASSES and (folds[idx] == f).all()
        if epoch_sel == "last": eps = [nep - 1]
        elif epoch_sel == "last2": eps = [nep - 2, nep - 1]
        elif epoch_sel == "ep2": eps = [min(2, nep - 1)]
        elif epoch_sel == "all": eps = list(range(nep))
        else: raise ValueError(epoch_sel)
        parts = []
        for e in eps:
            lg = np.load(f"reader-v3-out/{FOLD_DIRS[prefix][f]}/{prefix}_f{f}_ep{e}_logits.npy")
            assert lg.shape == (len(idx), 18) and np.isfinite(lg).all()
            parts.append(normz(lg) if len(eps) > 1 else lg.astype(np.float64))
        assert not seen[idx].any(); seen[idx] = True
        oof[idx] = np.mean(parts, axis=0)
    assert seen.all()
    return oof

signals = {}
for arm, prefix in ARMS.items():
    for sel in ["last", "last2", "ep2"]:
        signals[f"{arm}_{sel}"] = assemble(prefix, sel)
signals["ens3v3_last"] = np.mean([normz(signals[f"{a}_last"]) for a in ["q14b", "llama", "seed123"]], axis=0)
signals["ens3v3_last2"] = np.mean([normz(signals[f"{a}_last2"]) for a in ["q14b", "llama", "seed123"]], axis=0)
signals["ens4v3_last"] = np.mean([normz(signals[f"{a}_last"]) for a in ARMS], axis=0)
signals["ens3_last"] = signals["ens3v3_last"]  # joint/exp2 blocks below use primary
os.makedirs("gate17_out", exist_ok=True)
for name in ["ens3v3_last", "ens3v3_last2", "ens4v3_last", "q14b_last", "seed123_last", "llama_last"]:
    np.save(f"gate17_out/reader_{name}_oof.npy", signals[name].astype(np.float32))

def load(n): return np.load(f"outputs/{n}").astype(np.float64)
bb = [("q14v5", load("q14v5_honest_oof.npy"), 3), ("q8v5", load("q8v5_honest_oof.npy"), 2),
      ("ll8v5", load("ll8v5_honest_oof.npy"), 1), ("modernbert", load("modernbert_large_oof.npy"), 1)]
backbones = sum(w * normz(x) for _, x, w in bb) / 7.0
fam, glm = normz(load("466_fam_fmarg_deploy_oof.npy")), normz(load("glm_marginal_0.50_oof.npy"))
proxy = backbones + 0.02671 * fam + 0.07963 * glm
proxy_exp2 = backbones + 0.05 * fam + 0.16 * glm  # exp2 cross-fit cell, fixed here

def k2_samples(f, nseeds=48, base=8000):
    groups = {}
    for r in np.where(folds == f)[0]: groups.setdefault(prompts[r], []).append(r)
    gl = [np.array(v) for v in groups.values() if len(v) >= 2]
    out = []
    for s in range(nseeds):
        rng = np.random.default_rng(base + s)
        out.append(np.concatenate([rng.choice(g, 2, replace=False) for g in gl]))
    return out
samples = [k2_samples(f) for f in range(5)]
def eval_scores(S):
    pf = [float(np.mean([ba(y[s], S[s].argmax(1)) for s in samples[f]])) for f in range(5)]
    return pf, float(np.mean(pf))

res = {"criterion": "crossfit dK2>=+0.005 and >=4/5 folds positive", "signals": {}}
proxy_pf, proxy_k2 = eval_scores(proxy)
exp2_pf, exp2_k2 = eval_scores(proxy_exp2)
res["proxy"] = {"k2": proxy_k2, "k2_per_fold": proxy_pf, "grouped_BA": ba(y, proxy.argmax(1))}
res["proxy_exp2cell_fixed"] = {"k2": exp2_k2, "k2_per_fold": exp2_pf, "delta_vs_proxy": exp2_k2 - proxy_k2}
GRID = [0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40]
for name, sig in signals.items():
    rz = normz(sig); pred = sig.argmax(1)
    entry = {"grouped_BA": ba(y, pred),
             "per_fold_BA": [ba(y[folds == f], pred[folds == f]) for f in range(5)],
             "per_fold_acc_F1": [float((pred[folds == f] == y[folds == f]).mean()) for f in range(5)],
             "F2_corr_vs_proxy": float(np.corrcoef(rz.ravel(), normz(proxy).ravel())[0, 1])}
    entry["F1_max"] = max(entry["per_fold_acc_F1"])
    pf, k2 = eval_scores(rz); entry["k2_alone"] = k2
    # cross-fit w selection on grouped BA of other folds, eval held k2
    chosen, held = [], []
    for f in range(5):
        best = max(GRID, key=lambda w: ba(y[folds != f], (proxy + w * rz)[folds != f].argmax(1)))
        chosen.append(best)
        held.append(float(np.mean([ba(y[s], (proxy + best * rz)[s].argmax(1)) for s in samples[f]])))
    entry["blend_crossfit"] = {"chosen_w": chosen, "k2": float(np.mean(held)),
        "delta": float(np.mean(held) - proxy_k2),
        "per_fold_delta": [held[f] - proxy_pf[f] for f in range(5)],
        "folds_positive": int(sum(1 for f in range(5) if held[f] > proxy_pf[f]))}
    entry["blend_crossfit"]["verdict"] = ("PASS" if entry["blend_crossfit"]["delta"] >= 0.005
        and entry["blend_crossfit"]["folds_positive"] >= 4 else "FAIL")
    # fixed-w curve for the main ensembles only
    if name.startswith("ens"):
        entry["blend_fixed_w"] = {}
        for w in GRID:
            pf_w, k2_w = eval_scores(proxy + w * rz)
            entry["blend_fixed_w"][str(w)] = {"k2": k2_w, "delta": k2_w - proxy_k2,
                                              "per_fold_delta": [pf_w[f] - proxy_pf[f] for f in range(5)]}
    res["signals"][name] = entry
    print(name, "BA", round(entry["grouped_BA"], 4), "k2alone", round(k2, 4),
          "xfit delta", round(entry["blend_crossfit"]["delta"], 4),
          entry["blend_crossfit"]["chosen_w"], entry["blend_crossfit"]["folds_positive"], "/5",
          entry["blend_crossfit"]["verdict"], flush=True)

# Joint cross-fit: (wf, wg, w_reader ens3_last) selected on other folds
rz = normz(signals["ens3_last"])
cells = [(wf, wg, w) for wf in [0.02671, 0.05] for wg in [0.07963, 0.12, 0.16]
         for w in [0, 0.05, 0.10, 0.15, 0.20]]
chosen, held = [], []
for f in range(5):
    def score(cell):
        wf, wg, w = cell
        S = backbones + wf * fam + wg * glm + w * rz
        return ba(y[folds != f], S[folds != f].argmax(1))
    best = max(cells, key=score); chosen.append(best)
    wf, wg, w = best; S = backbones + wf * fam + wg * glm + w * rz
    held.append(float(np.mean([ba(y[s], S[s].argmax(1)) for s in samples[f]])))
res["joint_fam_glm_reader_xfit"] = {"chosen_cells": [list(c) for c in chosen],
    "k2": float(np.mean(held)), "delta_vs_proxy": float(np.mean(held) - proxy_k2),
    "per_fold_delta": [held[f] - proxy_pf[f] for f in range(5)],
    "folds_positive": int(sum(1 for f in range(5) if held[f] > proxy_pf[f]))}
# Reader on top of fixed exp2 cell
chosen, held = [], []
for f in range(5):
    best = max(GRID, key=lambda w: ba(y[folds != f], (proxy_exp2 + w * rz)[folds != f].argmax(1)))
    chosen.append(best)
    held.append(float(np.mean([ba(y[s], (proxy_exp2 + best * rz)[s].argmax(1)) for s in samples[f]])))
res["reader_on_exp2cell_xfit"] = {"chosen_w": chosen, "k2": float(np.mean(held)),
    "delta_vs_proxy": float(np.mean(held) - proxy_k2), "delta_vs_exp2cell": float(np.mean(held) - exp2_k2),
    "per_fold_delta_vs_proxy": [held[f] - proxy_pf[f] for f in range(5)]}
# reader14b reference, same protocol
try:
    r14 = normz(load("reader14b_fitcenter_oof.npy"))
    res["reader14b_ref"] = {"grouped_BA": ba(y, r14.argmax(1))}
    pf, k2 = eval_scores(proxy + 0.10 * r14)
    res["reader14b_ref"]["proxy+0.10_k2"] = k2
    res["reader14b_ref"]["proxy+0.10_delta"] = k2 - proxy_k2
except Exception as e:
    res["reader14b_ref"] = {"err": str(e)}
print(json.dumps({k: res[k] for k in ["proxy", "proxy_exp2cell_fixed",
      "joint_fam_glm_reader_xfit", "reader_on_exp2cell_xfit", "reader14b_ref"]}, indent=1))
res["primary"] = {"signal": "ens3v3_last", "verdict": res["signals"]["ens3v3_last"]["blend_crossfit"]["verdict"], "delta": res["signals"]["ens3v3_last"]["blend_crossfit"]["delta"]}
json.dump(res, open("gate17_out/gate_reader_v3_results.json", "w"), indent=1)
print("PRIMARY ens3v3_last", res["primary"])
print("DONE gate_reader_v3")
