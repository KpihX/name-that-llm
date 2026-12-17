#!/usr/bin/env python3
"""Exp.3 audit HGB nested grouped CV (2026-12-16) — CPU X machine, sklearn.
Bras (b) signaux propres+3 (10 signaux F1-PASS phase 3) : pour chaque fold
externe (folds.npy reader, prompt-disjoint), sélection de config HGB par
GroupKFold interne 4 folds sur les prompts de fit seulement, refit, éval fold
externe. Compare à config fixe (200,31) et au proxy déployable (blend w cross-fit).
Succès pré-déclaré (pistes 14/12) : outer grouped >= 0.70 -> piste rouverte.
Layout cwd: train.csv folds.npy outputs/*.npy gate16_out/reader_ens3_last_oof.npy
proxy OOFs in outputs/. Sortie hgb16_out/results.json
"""
import csv, json, os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows])
prompts = np.array([r["prompt_id"] for r in rows])
folds = np.load("folds.npy"); assert folds.shape == (2699,)

def ba(yy, pred):
    return float(np.mean([(pred[yy == c] == c).mean() for c in range(18) if (yy == c).any()]))
def normz(x):
    x = x.astype(np.float64)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
def load(n):
    a = np.load(f"outputs/{n}").astype(np.float64)
    assert a.shape == (2699, 18) and np.isfinite(a).all(), n
    return a

SIGNALS = [("fivefold_center", "lora_fivefold_center_oof.npy", "logits"),
           ("s7_center", "lora_s7_center_oof.npy", "logits"),
           ("utkarsh", "lora_utkarsh_oof.npy", "logits"),
           ("dariush", "lora_dariush_oof.npy", "logits"),
           ("tokattn_debl23", "lora_tokattn_debl23_oof.npy", "prob"),
           ("fivefold_plain", "lora_fivefold_plain_oof.npy", "logits"),
           ("s421", "421_centered_oof.npy", "logprob"),
           ("s434", "434_centered_oof.npy", "logprob"),
           ("pb115", "pb115_oof_logits.npy", "logprob"),
           ("tfidf", "night_clean_tfidf_oof.npy", "prob")]
feats, names = [], []
for name, fn, kind in SIGNALS:
    a = load(fn)
    if kind == "prob":
        assert a.min() >= -1e-9 and a.max() <= 1 + 1e-9, name
        a = np.log(np.clip(a, 1e-12, 1))
    feats.append(normz(a)); names.append(name)
X = np.concatenate(feats, axis=1)
print("X", X.shape, names, flush=True)
CONFIGS = [(100, 31, 1.0, 0.1), (200, 31, 1.0, 0.1), (100, 15, 1.0, 0.1),
           (200, 15, 1.0, 0.1), (300, 31, 1.0, 0.05)]
def hgb(cfg):
    it, leaves, l2, lr = cfg
    return HistGradientBoostingClassifier(max_iter=it, max_leaf_nodes=leaves,
        l2_regularization=l2, learning_rate=lr, early_stopping=False, random_state=0)
def inner_folds(fit_rows, seed=0):
    ps = sorted(set(prompts[fit_rows].tolist()))
    rng = np.random.default_rng(seed); rng.shuffle(ps)
    fold_of = {p: i % 4 for i, p in enumerate(ps)}
    return np.array([fold_of[p] for p in prompts[fit_rows]])

t0 = time.time()
oof_nested = np.zeros((2699, 18)); oof_fixed = np.zeros((2699, 18)); chosen = []
for f in range(5):
    te = np.where(folds == f)[0]; tr = np.where(folds != f)[0]
    inf = inner_folds(tr)
    scores = {}
    for cfg in CONFIGS:
        inner_oof = np.zeros((len(tr), 18))
        for g in range(4):
            itr, ite = tr[inf != g], tr[inf == g]
            m = hgb(cfg).fit(X[itr], y[itr])
            inner_oof[inf == g] = m.predict_proba(X[ite])
        scores[str(cfg)] = ba(y[tr], inner_oof.argmax(1))
    best = max(CONFIGS, key=lambda c: scores[str(c)])
    chosen.append({"outer_fold": f, "chosen": list(best), "inner_scores": scores})
    print(f"outer {f} chosen {best} inner { {k: round(v,4) for k,v in scores.items()} } "
          f"t={time.time()-t0:.0f}s", flush=True)
    oof_nested[te] = hgb(best).fit(X[tr], y[tr]).predict_proba(X[te])
    oof_fixed[te] = hgb((200, 31, 1.0, 0.1)).fit(X[tr], y[tr]).predict_proba(X[te])

def report(P, label):
    pred = P.argmax(1)
    return {"label": label, "grouped_BA": ba(y, pred),
            "per_fold_BA": [ba(y[folds == f], pred[folds == f]) for f in range(5)],
            "per_fold_acc": [float((pred[folds == f] == y[folds == f]).mean()) for f in range(5)]}
res = {"signals": names, "chosen": chosen,
       "nested": report(oof_nested, "nested"), "fixed_200_31": report(oof_fixed, "fixed"),
       "criterion_outer_ge_0.70": bool(report(oof_nested, "n")["grouped_BA"] >= 0.70),
       "elapsed_s": time.time() - t0}
# blend with deployable proxy, cross-fit w (log-prob space for HGB probs)
bb = [(load("q14v5_honest_oof.npy"), 3), (load("q8v5_honest_oof.npy"), 2),
      (load("ll8v5_honest_oof.npy"), 1), (load("modernbert_large_oof.npy"), 1)]
proxy = sum(w * normz(x) for x, w in bb) / 7.0 \
    + 0.02671 * normz(load("466_fam_fmarg_deploy_oof.npy")) \
    + 0.07963 * normz(load("glm_marginal_0.50_oof.npy"))
hz = normz(np.log(np.clip(oof_nested, 1e-12, 1)))
GRID = [0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
held, chw = [], []
for f in range(5):
    best_w = max(GRID, key=lambda w: ba(y[folds != f], (proxy + w * hz)[folds != f].argmax(1)))
    chw.append(best_w)
    held.append(ba(y[folds == f], (proxy + best_w * hz)[folds == f].argmax(1)))
base_pf = [ba(y[folds == f], proxy[folds == f].argmax(1)) for f in range(5)]
res["blend_proxy_xfit_grouped"] = {"chosen_w": chw, "per_fold_BA": held,
    "mean_BA": float(np.mean(held)), "proxy_per_fold_BA": base_pf,
    "proxy_mean_BA": float(np.mean(base_pf)),
    "delta_mean": float(np.mean(held) - np.mean(base_pf))}
os.makedirs("hgb16_out", exist_ok=True)
np.save("hgb16_out/hgb_nested_oof.npy", oof_nested.astype(np.float32))
json.dump(res, open("hgb16_out/hgb_nested_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print("DONE hgb_nested_audit")
