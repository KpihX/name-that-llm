#!/usr/bin/env python3
"""Night HGB stack rebuild — Name That LLM (CPU, local VM).

Own implementation (does NOT import repo scripts). Rebuilds the HistGradientBoosting
stack on the surviving full-train OOF signals in repo-nimda/assets/outputs/.

Features: row-wise z-scored (normz) OOF signals, all (2699, 18) in CLASSES order:
  - 12 x 425_c{TS,C24,U,T,MIS,OLM,MB,L3,Q14,Q8,TSVM,LGB}_k150_oof.npy (logits)
  - lora14b_e2 / p2x_g1 / p9 centered_group_oof (probabilities -> log)
  - kokatrn_centered_pref_oof (unnormalised positive scores -> log1p)
  - modernbert_oof_logits (logits)
  Optional 3 (log-probs, used as-is) in a second variant:
  - 421_centered_oof, 434_centered_oof, pb115_oof_logits

Evaluation: honest prompt-grouped 5-fold CV (150 prompts shuffled with seed 0,
30 prompts/fold). Two scores per config:
  (a) grouped argmax balanced accuracy, per fold + overall
  (b) k=2 protocol (canonical_gate.score_from_w, non-distinct): per fold, 16 seeds,
      2 rows sampled per prompt group, BA on sampled rows; mean over seeds/folds,
      95% CI by bootstrap over the 5 per-fold means (exp227 stats(), 20000 draws).

Guards: per-fold BA spread, per-family recall, F2-style correlation of each signal
to the stack OOF (flag > 0.88 redundant).

Family-head variant: 6-way family HGB + within-family specialist HGBs on the same X
and folds, blend 0.5 flat + 0.5 hierarchical; plus a class-weighted family-head
variant (sample_weight = 1 / family frequency).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
CODE = OUT
TRAIN = ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv"

CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
K = 18
HALLEY = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
    "claude-opus-5", "claude-sonnet-5", "qwen3.8-max", "glm-5.3",
    "glm-5.3-flash", "kimi-k3",
]
HALLEY_TO_CLASSES = [HALLEY.index(c) for c in CLASSES]

# CORRECTION (verified 2026-12-09, this run): the three lora14b_*_centered_group_oof
# files ship in HALLEY column order, NOT CLASSES order. As-is argmax BA ~0.17;
# after HALLEY->CLASSES permutation 0.675-0.680, and the best-permutation check
# (Hungarian on the confusion matrix) equals the HALLEY permutation exactly,
# so the permutation is proven, not fitted. The other files are CLASSES order
# as-is (HALLEY permutation destroys them: e.g. kokatrn 0.548 -> 0.153).
FAMILIES = {
    "Claude": [0, 1, 2, 3, 4],
    "Gemini": [5, 6, 7, 8],
    "GLM": [9, 10],
    "GPT": [11, 12, 13, 14, 15],
    "Kimi": [16],
    "Qwen": [17],
}
FAM_NAMES = list(FAMILIES.keys())
FAM_OF_CLASS = np.array([next(f for f, cs in FAMILIES.items() if c in cs) for c in range(K)])
FAM_IDX = {f: i for i, f in enumerate(FAM_NAMES)}

BASE12 = ["TS", "C24", "U", "T", "MIS", "OLM", "MB", "L3", "Q14", "Q8", "TSVM", "LGB"]
SIGNALS_17 = (
    [(f"425_c{s}_k150", OUT / f"425_c{s}_k150_oof.npy", "logits") for s in BASE12]
    + [
        ("lora_e2", OUT / "lora14b_e2_centered_group_oof.npy", "prob_halley"),
        ("lora_p2x_g1", OUT / "lora14b_p2x_g1_centered_group_oof.npy", "prob_halley"),
        ("lora_p9", OUT / "lora14b_p9_centered_group_oof.npy", "prob_halley"),
        ("kokatrn", OUT / "kokatrn_centered_pref_oof.npy", "log1p"),
        ("modernbert", OUT / "modernbert_oof_logits.npy", "logits"),
    ]
)
SIGNALS_OPT3 = [
    ("s421", OUT / "421_centered_oof.npy", "logprob"),
    ("s434", OUT / "434_centered_oof.npy", "logprob"),
    ("pb115", OUT / "pb115_oof_logits.npy", "logprob"),
]
CONFIGS = [(100, 15, 1.0, 0.1), (200, 15, 1.0, 0.1), (100, 31, 1.0, 0.1), (200, 31, 1.0, 0.1)]


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def load_signal(name, path, kind, n):
    a = np.asarray(np.load(path), dtype=float)
    assert a.shape == (n, K), f"{name}: shape {a.shape} != {(n, K)}"
    assert np.isfinite(a).all(), f"{name}: non-finite values"
    if kind == "prob_halley":
        a = a[:, HALLEY_TO_CLASSES]
        assert a.min() >= 0 and a.max() <= 1 and np.allclose(a.sum(1), 1, atol=0.02), \
            f"{name}: not probabilities"
        a = np.log(np.clip(a, 1e-12, 1))
    elif kind == "prob":
        assert a.min() >= 0 and a.max() <= 1 and np.allclose(a.sum(1), 1, atol=0.02), \
            f"{name}: not probabilities"
        a = np.log(np.clip(a, 1e-12, 1))
    elif kind == "log1p":
        assert a.min() >= 0, f"{name}: negative values for log1p"
        a = np.log1p(a)
    elif kind in ("logits", "logprob"):
        pass
    else:
        raise ValueError(kind)
    return normz(a)


def make_folds(groups, seed=0):
    """5 grouped folds: shuffle the 150 prompts (seed 0), 30 prompts per fold."""
    rng = np.random.default_rng(seed)
    prompts = np.array(sorted(set(groups.tolist())))
    rng.shuffle(prompts)
    fold_of_prompt = {p: i // 30 for i, p in enumerate(prompts)}
    return np.array([fold_of_prompt[g] for g in groups])


def k2_sample(group_rows, seed):
    rng = np.random.default_rng(seed)
    sel = []
    for idx in group_rows:
        sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
    return np.array(sel)


def k2_score(P, y, folds, groups, seeds=range(16)):
    """k=2 protocol on OOF probs P: per-fold mean over seeds; bootstrap CI over folds."""
    per_fold = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        teset = set(te.tolist())
        gidx = [np.intersect1d(np.where(groups == p)[0], te) for p in sorted(set(groups[te].tolist()))]
        gidx = [g for g in gidx if len(g) >= 2]
        pred = P[te].argmax(1)
        pos = {r: i for i, r in enumerate(te)}
        accs = []
        for sd in seeds:
            s = k2_sample(gidx, sd)
            loc = np.array([pos[r] for r in s])
            accs.append(balanced_accuracy_score(y[s], pred[loc]))
        per_fold[f] = float(np.mean(accs))
    a = np.array(list(per_fold.values()))
    rng = np.random.default_rng(7)
    b = np.array([rng.choice(a, len(a), replace=True).mean() for _ in range(20000)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"per_fold": per_fold, "mean": float(a.mean()),
            "ci95": [float(lo), float(hi)]}


def grouped_argmax(P, y, folds):
    per_fold = {f: float(balanced_accuracy_score(y[folds == f], P[folds == f].argmax(1)))
                for f in range(5)}
    overall = float(balanced_accuracy_score(y, P.argmax(1)))
    return {"per_fold": per_fold, "overall": overall}


def hgb(max_iter, leaves, l2, lr):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, max_leaf_nodes=leaves, l2_regularization=l2,
        learning_rate=lr, early_stopping=False, random_state=0)


def fit_oof(X, y, folds, cfg, sample_weight=None):
    P = np.zeros((len(y), K))
    for f in range(5):
        tr, te = folds != f, folds == f
        m = hgb(*cfg)
        m.fit(X[tr], y[tr],
              sample_weight=None if sample_weight is None else sample_weight[tr])
        P[te] = m.predict_proba(X[te])
    return P


def family_blend_oof(X, y, folds, cfg, weighted_head=False):
    """Flat P is computed by caller; here: family head + specialists -> hier P, blend."""
    fam_y = np.array([FAM_IDX[f] for f in FAM_OF_CLASS[y]])
    fam_w = None
    if weighted_head:
        cnt = np.bincount(fam_y, minlength=6).astype(float)
        fam_w = 1.0 / cnt[fam_y]
    P_hier = np.zeros((len(y), K))
    for f in range(5):
        tr, te = folds != f, folds == f
        head = HistGradientBoostingClassifier(
            max_iter=cfg[0], max_leaf_nodes=cfg[1], l2_regularization=cfg[2],
            learning_rate=cfg[3], early_stopping=False, random_state=0)
        head.fit(X[tr], fam_y[tr],
                 sample_weight=None if fam_w is None else fam_w[tr])
        pfam = head.predict_proba(X[te])  # (n_te, 6) in FAM_NAMES order
        for fi, fname in enumerate(FAM_NAMES):
            cls = FAMILIES[fname]
            if len(cls) == 1:
                P_hier[te, cls[0]] = pfam[:, fi]
                continue
            local = np.array([cls.index(c) for c in y[tr][np.isin(y[tr], cls)]])
            spec = hgb(*cfg)
            spec.fit(X[tr][np.isin(y[tr], cls)], local)
            ps = spec.predict_proba(X[te])  # (n_te, len(cls))
            P_hier[np.ix_(te, cls)] = pfam[:, [fi]] * ps
    return P_hier


def per_family_recall(P, y):
    pred = P.argmax(1)
    out = {}
    for fname, cls in FAMILIES.items():
        m = np.isin(y, cls)
        out[fname] = float((pred[m] == y[m]).mean())
    per_class = {CLASSES[c]: float((pred[y == c] == c).mean()) for c in range(K)}
    return out, per_class


def main():
    t0 = time.time()
    train = pd.read_csv(TRAIN)
    y = np.array([CLASSES.index(m) for m in train["model"]])
    groups = train["prompt_id"].values
    n = len(train)
    assert n == 2699 and len(set(groups.tolist())) == 150
    folds = make_folds(groups, seed=0)
    print(f"train {n} rows, {len(set(groups.tolist()))} prompts, folds sizes "
          f"{[int((folds == f).sum()) for f in range(5)]}", flush=True)

    # ---- load signals -------------------------------------------------
    Z, raw = {}, {}
    for name, path, kind in SIGNALS_17:
        raw[name] = np.asarray(np.load(path), dtype=float)
        Z[name] = load_signal(name, path, kind, n)
    opt_ok = {}
    for name, path, kind in SIGNALS_OPT3:
        try:
            opt_ok[name] = load_signal(name, path, kind, n)
            raw[name] = np.asarray(np.load(path), dtype=float)
        except Exception as e:
            print(f"OPTIONAL {name} skipped: {e}", flush=True)

    # ---- sanity: single-signal grouped argmax BA ----------------------
    print("\n== single-signal grouped argmax BA (all rows, OOF signals) ==", flush=True)
    single = {}
    for name, a in raw.items():
        if name == "kokatrn":
            aa = np.log1p(a)
        elif name.startswith("lora_"):
            aa = np.log(np.clip(a[:, HALLEY_TO_CLASSES], 1e-12, 1))  # HALLEY order -> CLASSES
        else:
            aa = a
        single[name] = float(balanced_accuracy_score(y, aa.argmax(1)))
        print(f"  {name:16s} {single[name]:.4f}", flush=True)
    print(f"  sanity 425_cTS_k150 = {single['425_cTS_k150']:.4f} (expect ~0.65-0.70 grouped)", flush=True)
    print(f"  sanity modernbert   = {single['modernbert']:.4f} (expect ~0.4-0.5)", flush=True)

    X17 = np.concatenate([Z[k] for k, _, _ in SIGNALS_17], axis=1)
    print(f"\nX17 shape {X17.shape} (17 signals x 18 = 306 features)", flush=True)

    # ---- flat HGB configs ---------------------------------------------
    results = {}
    for cfg in CONFIGS:
        key = f"i{cfg[0]}_l{cfg[1]}"
        t1 = time.time()
        P = fit_oof(X17, y, folds, cfg)
        np.save(CODE / f"night_hgb_{key}_oof.npy", P)
        ga = grouped_argmax(P, y, folds)
        k2 = k2_score(P, y, folds, groups)
        results[key] = {"cfg": cfg, "grouped": ga, "k2": k2}
        print(f"\n[{key}] {time.time()-t1:.0f}s grouped overall={ga['overall']:.4f} "
              f"per-fold={[round(v,4) for v in ga['per_fold'].values()]}", flush=True)
        print(f"[{key}] k2 mean={k2['mean']:.4f} CI95=[{k2['ci95'][0]:.4f},{k2['ci95'][1]:.4f}] "
              f"per-fold={[round(v,4) for v in k2['per_fold'].values()]}", flush=True)

    best_key = max(results, key=lambda k: results[k]["grouped"]["overall"])
    best_cfg = results[best_key]["cfg"]
    P_best = np.load(CODE / f"night_hgb_{best_key}_oof.npy")
    print(f"\nBEST flat config by grouped BA: {best_key} {best_cfg} "
          f"grouped={results[best_key]['grouped']['overall']:.4f}", flush=True)

    # ---- guards on best config ----------------------------------------
    fam_rec, per_class = per_family_recall(P_best, y)
    print("\n== per-family recall (best flat, overall OOF argmax) ==", flush=True)
    for f, r in fam_rec.items():
        print(f"  {f:8s} {r:.4f}", flush=True)
    print("  worst classes:", sorted(per_class.items(), key=lambda kv: kv[1])[:5], flush=True)

    print("\n== F2-style: Pearson corr of each signal (flattened z) vs stack OOF log-probs ==", flush=True)
    logP = np.log(np.clip(P_best, 1e-12, 1))
    f2 = {}
    for name, z in list(Z.items()) + list(opt_ok.items()):
        c = float(np.corrcoef(z.ravel(), logP.ravel())[0, 1])
        f2[name] = c
        flag = "  <-- REDUNDANT >0.88" if c > 0.88 else ""
        print(f"  {name:16s} {c:.4f}{flag}", flush=True)

    # ---- optional-3 variant (20 signals) with best cfg ----------------
    res20 = None
    if len(opt_ok) == 3:
        X20 = np.concatenate([X17] + [opt_ok[k] for k in ["s421", "s434", "pb115"]], axis=1)
        t1 = time.time()
        P20 = fit_oof(X20, y, folds, best_cfg)
        np.save(CODE / f"night_hgb_{best_key}_plus3_oof.npy", P20)
        ga20 = grouped_argmax(P20, y, folds)
        k220 = k2_score(P20, y, folds, groups)
        res20 = {"grouped": ga20, "k2": k220, "n_signals": 20}
        print(f"\n[20-signal {best_key}] {time.time()-t1:.0f}s grouped={ga20['overall']:.4f} "
              f"k2={k220['mean']:.4f} CI95=[{k220['ci95'][0]:.4f},{k220['ci95'][1]:.4f}]", flush=True)

    # ---- family-head variants (best flat cfg) -------------------------
    fam_results = {}
    for weighted in (False, True):
        t1 = time.time()
        P_hier = family_blend_oof(X17, y, folds, best_cfg, weighted_head=weighted)
        P_blend = 0.5 * P_best + 0.5 * P_hier
        np.save(CODE / f"night_hgb_{best_key}_fam{'_w' if weighted else ''}_blend_oof.npy", P_blend)
        ga_b = grouped_argmax(P_blend, y, folds)
        k2_b = k2_score(P_blend, y, folds, groups)
        ga_h = grouped_argmax(P_hier, y, folds)
        fam_results["weighted" if weighted else "plain"] = {
            "blend_grouped": ga_b, "blend_k2": k2_b, "hier_only_grouped": ga_h}
        print(f"\n[family {'weighted' if weighted else 'plain'} blend] {time.time()-t1:.0f}s "
              f"grouped={ga_b['overall']:.4f} k2={k2_b['mean']:.4f} "
              f"CI95=[{k2_b['ci95'][0]:.4f},{k2_b['ci95'][1]:.4f}] "
              f"(hier-only grouped={ga_h['overall']:.4f})", flush=True)
        fr, _ = per_family_recall(P_blend, y)
        print(f"  blend per-family recall: { {k: round(v,3) for k,v in fr.items()} }", flush=True)

    meta = {
        "classes": CLASSES, "n": n, "n_prompts": 150,
        "folds": "GroupKFold-style: 150 prompts shuffled seed 0, 30 prompts/fold",
        "signals_17": [k for k, _, _ in SIGNALS_17],
        "optional3_included": list(opt_ok.keys()),
        "single_signal_grouped_ba": single,
        "configs": results,
        "best_key": best_key, "best_cfg": list(best_cfg),
        "per_family_recall_best": fam_rec, "per_class_recall_best": per_class,
        "f2_corr_vs_stack": f2,
        "plus3_20signal": res20,
        "family_variants": fam_results,
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(CODE / "night_hgb_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"\nDONE in {time.time()-t0:.0f}s. Meta -> {CODE/'night_hgb_meta.json'}", flush=True)
    return meta


if __name__ == "__main__":
    main()
