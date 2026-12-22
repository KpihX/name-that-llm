#!/usr/bin/env python3
"""Gate piste F (2026-12-21, pre-declared before any result) — different-family
backbones (mistral/granite/phi/smollm), folds2, recipe qmlp2 exact.
PRIMARY per arm (ep3): blend cross-fit k2 fresh48 base 60000 must pass BOTH
bases: delta >= +0.005 and >=4/5 folds positive vs deployed proxy AND vs
exp2 cell. (Lesson v62: gain vs proxy alone anti-transferred, -0.0022 vs exp2.)
Secondary/exploratory: last2, fixed w=0.08, 4-arm ensemble mean normz.
CPU numpy on X machine. Layout: train.csv folds2.npy outputs/*.npy
fam-out/<arm>/<host>/<arm>_f{f}_{meta.json,ep{e}_logits.npy}
Args: arm=host0,host1,host2,host3,host4 [...]"""
import csv, json, sys
import numpy as np

CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
ARMS = {}
for a in sys.argv[1:]:
    arm, hosts = a.split("=")
    ARMS[arm] = hosts.split(","); assert len(ARMS[arm]) == 5
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows])
prompts = [r["prompt_id"] for r in rows]
folds = np.load("folds2.npy"); assert folds.shape == (2699,) and len(rows) == 2699

def ba(yy, pred):
    return float(np.mean([(pred[yy == c] == c).mean() for c in range(18) if (yy == c).any()]))
def normz(x):
    x = x.astype(np.float64)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

def assemble(arm, epoch_sel):
    oof = np.zeros((2699, 18)); seen = np.zeros(2699, bool)
    for f in range(5):
        d = f"fam-out/{arm}/{ARMS[arm][f]}"
        meta = json.load(open(f"{d}/{arm}_f{f}_meta.json"))
        idx = np.array(meta["rows"]); nep = len(meta["hist"])
        assert meta["classes"] == CLASSES and (folds[idx] == f).all(), (arm, f, "meta/folds2 mismatch")
        assert meta["head"] == "mlp" and meta["seed"] == 42 and meta["bs"] == 8 and nep == 4
        eps = [nep - 1] if epoch_sel == "last" else [nep - 2, nep - 1]
        parts = []
        for e in eps:
            lg = np.load(f"{d}/{arm}_f{f}_ep{e}_logits.npy")
            assert lg.shape == (len(idx), 18) and np.isfinite(lg).all()
            parts.append(normz(lg) if len(eps) > 1 else lg.astype(np.float64))
        assert not seen[idx].any(); seen[idx] = True
        oof[idx] = np.mean(parts, axis=0)
    assert seen.all()
    return oof

def load(n): return np.load(f"outputs/{n}").astype(np.float64)
bb = [(load("q14v5_honest_oof.npy"), 3), (load("q8v5_honest_oof.npy"), 2),
      (load("ll8v5_honest_oof.npy"), 1), (load("modernbert_large_oof.npy"), 1)]
backbones = sum(w * normz(x) for x, w in bb) / 7.0
fam, glm = normz(load("466_fam_fmarg_deploy_oof.npy")), normz(load("glm_marginal_0.50_oof.npy"))
proxy = backbones + 0.02671 * fam + 0.07963 * glm
proxy_exp2 = backbones + 0.05 * fam + 0.16 * glm

def k2_samples(f, nseeds=48, base=60000):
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
res = {"criterion_primary": "per arm ep3 crossfit dK2>=+0.005 and >=4/5 vs proxy AND vs exp2, k2 base60000",
       "arms_hosts": ARMS, "signals": {}}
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
    pf_w, k2_w = eval_scores(proxy + 0.08 * rz)
    entry["fixed_w0.08_vs_proxy"] = {"delta": k2_w - proxy_k2,
        "per_fold_delta": [pf_w[f] - proxy_pf[f] for f in range(5)]}
    entry["dual_pass"] = all(entry[k]["delta"] >= 0.005 and entry[k]["folds_positive"] >= 4
                             for k in ("vs_proxy", "vs_exp2cell"))
    res["signals"][name] = entry
    np.save(f"fam_{name}_oof.npy", sig.astype(np.float32))
    print(name, "BA", round(entry["grouped_BA"], 4),
          "vsProxy d", round(entry["vs_proxy"]["delta"], 4), entry["vs_proxy"]["folds_positive"], "/5",
          "vsExp2 d", round(entry["vs_exp2cell"]["delta"], 4), entry["vs_exp2cell"]["folds_positive"], "/5",
          "dual", entry["dual_pass"], flush=True)
    return rz

rzs = []
for arm in ARMS:
    rzs.append(evaluate(f"{arm}_last", assemble(arm, "last")))
    evaluate(f"{arm}_last2", assemble(arm, "last2"))
if len(rzs) > 1:
    evaluate("ens_all_last", np.mean(rzs, axis=0))
res["PRIMARY_PASS_ARMS"] = [a for a in ARMS if res["signals"][f"{a}_last"]["dual_pass"]]
json.dump(res, open("gate_fam_results.json", "w"), indent=1)
print("PRIMARY_PASS_ARMS", res["PRIMARY_PASS_ARMS"])
