#!/usr/bin/env python3
"""Night phase 2 — clean-signals HGB stack (CPU, local VM).

Own implementation (does NOT import repo scripts, does NOT import night_hgb.py).
Signals are ONLY clean-provenance public-head OOFs (F1-checked in
night_phase2_f1.py, all outer-fold acc < 0.75) plus a fresh TF-IDF OOF
regenerated here from train.csv:
  - lora_fivefold_center (logits), lora_s7_center (logits),
    lora_utkarsh (logits), lora_dariush (logits),
    lora_tokattn_debl23 (probs -> log), lora_fivefold_plain (logits)
  - tfidf word+char LogReg OOF (probs -> log), GroupKFold-style folds:
    same 150-prompt seed-0 shuffle as phase 1 (30 prompts/fold).

Evaluation: honest prompt-grouped 5-fold CV (seed 0). Scores:
  (a) grouped argmax balanced accuracy, per fold + overall
  (b) k=2 protocol exactly as phase 1 (canonical_gate.score_from_w,
      non-distinct): per fold, 16 seeds, 2 rows sampled per prompt group,
      BA on sampled rows; 95% CI by bootstrap over the 5 per-fold means
      (20000 draws, seed 7).
Models: HistGradientBoostingClassifier(early_stopping=False, random_state=0),
configs (100,31,1.0,0.1) and (200,31,1.0,0.1) — the phase-1 configs.
Features: each OOF signal row-wise z-scored (normz), as in phase 1.

Outputs: code/night_clean_hgb_oof.npy (best config by grouped BA),
code/night_clean_hgb_i{100,200}_l31_oof.npy, code/night_clean_tfidf_oof.npy,
code/night_clean_hgb_meta.json, code/night_clean_hgb.log.
No Kaggle call, no submission, no leaderboard tuning.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "assets" / "outputs"
TRAIN = ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv"

CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
K = 18
FAMILIES = {
    "Claude": [0, 1, 2, 3, 4],
    "Gemini": [5, 6, 7, 8],
    "GLM": [9, 10],
    "GPT": [11, 12, 13, 14, 15],
    "Kimi": [16],
    "Qwen": [17],
}
SIGNALS = [
    ("lora_fivefold_center", CODE / "lora_fivefold_center_oof.npy", "logits"),
    ("lora_s7_center", CODE / "lora_s7_center_oof.npy", "logits"),
    ("lora_utkarsh", CODE / "lora_utkarsh_oof.npy", "logits"),
    ("lora_dariush", CODE / "lora_dariush_oof.npy", "logits"),
    ("lora_tokattn_debl23", CODE / "lora_tokattn_debl23_oof.npy", "prob"),
    ("lora_fivefold_plain", CODE / "lora_fivefold_plain_oof.npy", "logits"),
]
CONFIGS = [(100, 31, 1.0, 0.1), (200, 31, 1.0, 0.1)]


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def load_signal(name, path, kind, n):
    a = np.asarray(np.load(path, allow_pickle=False), dtype=float)
    assert a.shape == (n, K), f"{name}: shape {a.shape} != {(n, K)}"
    assert np.isfinite(a).all(), f"{name}: non-finite values"
    if kind == "prob":
        assert a.min() >= 0 and a.max() <= 1 and np.allclose(a.sum(1), 1, atol=0.02), \
            f"{name}: not probabilities (min {a.min():.4f}, max {a.max():.4f})"
        a = np.log(np.clip(a, 1e-12, 1))
    elif kind == "logits":
        pass
    else:
        raise ValueError(kind)
    return normz(a)


def make_folds(groups, seed=0):
    """Same folds as phase 1: 150 prompts shuffled with seed 0, 30 prompts/fold."""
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
    per_fold = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        gidx = [np.intersect1d(np.where(groups == p)[0], te)
                for p in sorted(set(groups[te].tolist()))]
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


def tfidf_oof(X_text, y, folds):
    """Fresh word+char TF-IDF LogReg OOF (prototype_baseline.py model D),
    fit inside each seed-0 grouped fold. Returns (2699,18) probabilities."""
    P = np.zeros((len(y), K))
    for f in range(5):
        t1 = time.time()
        tr, te = folds != f, folds == f
        pipe = Pipeline([
            ("u", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                      sublinear_tf=True, min_df=2)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      max_features=30000, sublinear_tf=True, min_df=2)),
            ])),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")),
        ])
        pipe.fit(X_text[tr], y[tr])
        P[te] = pipe.predict_proba(X_text[te])
        print(f"  tfidf fold {f}: {time.time()-t1:.0f}s, "
              f"fold BA={balanced_accuracy_score(y[te], P[te].argmax(1)):.4f}", flush=True)
    return P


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
    X_text = train["text"].astype(str).values
    n = len(train)
    assert n == 2699 and len(set(groups.tolist())) == 150
    folds = make_folds(groups, seed=0)
    print(f"train {n} rows, 150 prompts, folds sizes "
          f"{[int((folds == f).sum()) for f in range(5)]}", flush=True)

    # ---- load clean signals -------------------------------------------
    Z, raw = {}, {}
    for name, path, kind in SIGNALS:
        raw[name] = np.asarray(np.load(path, allow_pickle=False), dtype=float)
        Z[name] = load_signal(name, path, kind, n)
    print("\n== single-signal grouped argmax BA (all rows, OOF signals) ==", flush=True)
    single = {}
    for name, a in raw.items():
        aa = np.log(np.clip(a, 1e-12, 1)) if name == "lora_tokattn_debl23" else a
        single[name] = float(balanced_accuracy_score(y, aa.argmax(1)))
        print(f"  {name:22s} {single[name]:.4f}", flush=True)

    # ---- fresh TF-IDF OOF ----------------------------------------------
    print("\n== TF-IDF word+char LogReg OOF (seed-0 grouped folds) ==", flush=True)
    P_tfidf = tfidf_oof(X_text, y, folds)
    np.save(CODE / "night_clean_tfidf_oof.npy", P_tfidf.astype(np.float32))
    ga_tfidf = grouped_argmax(P_tfidf, y, folds)
    print(f"  TF-IDF OOF grouped BA overall={ga_tfidf['overall']:.4f} "
          f"per-fold={[round(v, 4) for v in ga_tfidf['per_fold'].values()]}", flush=True)
    single["tfidf_word_char_logreg"] = ga_tfidf["overall"]
    Z["tfidf"] = normz(np.log(np.clip(P_tfidf, 1e-12, 1)))
    raw["tfidf"] = P_tfidf

    X = np.concatenate([Z[k] for k, _, _ in SIGNALS] + [Z["tfidf"]], axis=1)
    print(f"\nX clean shape {X.shape} (7 signals x 18 = 126 features)", flush=True)

    # ---- flat HGB configs ----------------------------------------------
    results = {}
    for cfg in CONFIGS:
        key = f"i{cfg[0]}_l{cfg[1]}"
        t1 = time.time()
        P = np.zeros((n, K))
        for f in range(5):
            tr, te = folds != f, folds == f
            m = hgb(*cfg)
            m.fit(X[tr], y[tr])
            P[te] = m.predict_proba(X[te])
        np.save(CODE / f"night_clean_hgb_{key}_oof.npy", P)
        ga = grouped_argmax(P, y, folds)
        k2 = k2_score(P, y, folds, groups)
        results[key] = {"cfg": cfg, "grouped": ga, "k2": k2}
        print(f"\n[{key}] {time.time()-t1:.0f}s grouped overall={ga['overall']:.4f} "
              f"per-fold={[round(v, 4) for v in ga['per_fold'].values()]}", flush=True)
        print(f"[{key}] k2 mean={k2['mean']:.4f} CI95=[{k2['ci95'][0]:.4f},{k2['ci95'][1]:.4f}] "
              f"per-fold={[round(v, 4) for v in k2['per_fold'].values()]}", flush=True)

    best_key = max(results, key=lambda k: results[k]["grouped"]["overall"])
    best_cfg = results[best_key]["cfg"]
    P_best = np.load(CODE / f"night_clean_hgb_{best_key}_oof.npy")
    np.save(CODE / "night_clean_hgb_oof.npy", P_best)
    print(f"\nBEST clean config by grouped BA: {best_key} {best_cfg} "
          f"grouped={results[best_key]['grouped']['overall']:.4f} "
          f"-> saved as night_clean_hgb_oof.npy", flush=True)

    fam_rec, per_class = per_family_recall(P_best, y)
    print("\n== per-family recall (best clean, overall OOF argmax) ==", flush=True)
    for f, r in fam_rec.items():
        print(f"  {f:8s} {r:.4f}", flush=True)
    print("  worst classes:", sorted(per_class.items(), key=lambda kv: kv[1])[:5], flush=True)

    print("\n== F2-style: Pearson corr of each signal (flattened z) vs stack OOF log-probs ==", flush=True)
    logP = np.log(np.clip(P_best, 1e-12, 1))
    f2 = {}
    for name, z in Z.items():
        c = float(np.corrcoef(z.ravel(), logP.ravel())[0, 1])
        f2[name] = c
        flag = "  <-- REDUNDANT >0.88" if c > 0.88 else ""
        print(f"  {name:22s} {c:.4f}{flag}", flush=True)

    meta = {
        "classes": CLASSES, "n": n, "n_prompts": 150,
        "folds": "GroupKFold-style: 150 prompts shuffled seed 0, 30 prompts/fold (same as phase 1)",
        "signals": [k for k, _, _ in SIGNALS] + ["tfidf_word_char_logreg"],
        "f1": "all 6 lora signals F1-PASS (outer-fold acc < 0.75), see night_phase2_f1.json; "
              "tfidf is a fresh in-fold fit, no outer provenance to check",
        "single_signal_grouped_ba": single,
        "tfidf_oof_grouped": ga_tfidf,
        "configs": results,
        "best_key": best_key, "best_cfg": list(best_cfg),
        "per_family_recall_best": fam_rec, "per_class_recall_best": per_class,
        "f2_corr_vs_stack": f2,
        "references": {
            "phase1_20signal_grouped": 0.8540, "phase1_20signal_k2": 0.8563,
            "tfidf_prototype_grouped": 0.2993, "baseline_cv_to_beat": 0.751648,
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(CODE / "night_clean_hgb_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"\nDONE in {time.time()-t0:.0f}s. Meta -> {CODE/'night_clean_hgb_meta.json'}", flush=True)
    return meta


if __name__ == "__main__":
    main()
