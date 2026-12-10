#!/usr/bin/env python3
"""Night phase 3b — clean-signals stack + the 3 F1-verified delta signals.

Own implementation (does NOT import repo scripts). Follows night_clean_hgb.py
(phase 2) exactly, except it adds s421 / s434 / pb115 to the clean set:
  - 6 F1-PASS LoRA OOFs + fresh TF-IDF OOF (reused from phase 2,
    assets/outputs/night_clean_tfidf_oof.npy — same seed-0 grouped folds)
  - + s421, s434, pb115: F1 verified in night_phase3_f1_plus3.py
    (worst outer-fold acc 0.293 / 0.117 / 0.267, all < 0.75).

Question: in phase 1 the +3 fixed GLM (recall 0.630 -> 0.873) and added
+0.028 grouped BA. Do they do the same in the clean stack, whose GLM
recall was only 0.317? Expectation from phase 2: even +0.028 only reaches
~0.63, still far below the 0.7516 bar — this is a diagnostic, not a
submission candidate by itself.

Evaluation: honest prompt-grouped 5-fold CV (seed 0, same folds as
phases 1-2). Scores: (a) grouped argmax BA, (b) k=2 protocol (same as
phase 1/2). Models: HGB (100,31) and (200,31) — the phase-1 configs.
Features: each OOF signal row-wise z-scored (normz).

Outputs: assets/outputs/night_clean_plus3_{i100,i200}_l31_oof.npy,
night_clean_plus3_oof.npy (best config), night_clean_plus3_meta.json.
No Kaggle call, no submission, no leaderboard tuning.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "assets" / "outputs"
WS = Path.home() / "workspace" / "hackathon-llm"
TRAIN = WS / "resources" / "name-that-llm" / "train.csv"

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
CLEAN_SIGNALS = [
    ("lora_fivefold_center", CODE / "lora_fivefold_center_oof.npy", "logits"),
    ("lora_s7_center", CODE / "lora_s7_center_oof.npy", "logits"),
    ("lora_utkarsh", CODE / "lora_utkarsh_oof.npy", "logits"),
    ("lora_dariush", CODE / "lora_dariush_oof.npy", "logits"),
    ("lora_tokattn_debl23", CODE / "lora_tokattn_debl23_oof.npy", "prob"),
    ("lora_fivefold_plain", CODE / "lora_fivefold_plain_oof.npy", "logits"),
]
PLUS3 = [
    ("s421", CODE / "421_centered_oof.npy", "logprob"),
    ("s434", CODE / "434_centered_oof.npy", "logprob"),
    ("pb115", CODE / "pb115_oof_logits.npy", "logprob"),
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
            f"{name}: not probabilities"
        a = np.log(np.clip(a, 1e-12, 1))
    return normz(a)


def make_folds(groups, seed=0):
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

    Z, raw = {}, {}
    for name, path, kind in CLEAN_SIGNALS + PLUS3:
        raw[name] = np.asarray(np.load(path, allow_pickle=False), dtype=float)
        Z[name] = load_signal(name, path, kind, n)
    P_tfidf = np.load(CODE / "night_clean_tfidf_oof.npy").astype(float)
    assert P_tfidf.shape == (n, K)
    Z["tfidf"] = normz(np.log(np.clip(P_tfidf, 1e-12, 1)))
    raw["tfidf"] = P_tfidf

    print("== single-signal grouped argmax BA (all rows) ==", flush=True)
    single = {}
    for name, a in raw.items():
        aa = np.log(np.clip(a, 1e-12, 1)) if name == "lora_tokattn_debl23" else a
        single[name] = float(balanced_accuracy_score(y, aa.argmax(1)))
        print(f"  {name:22s} {single[name]:.4f}", flush=True)

    X = np.concatenate(
        [Z[k] for k, _, _ in CLEAN_SIGNALS + PLUS3] + [Z["tfidf"]], axis=1)
    print(f"\nX clean+3 shape {X.shape} (10 signals x 18 = 180 features)", flush=True)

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
        np.save(CODE / f"night_clean_plus3_{key}_oof.npy", P)
        ga = grouped_argmax(P, y, folds)
        k2 = k2_score(P, y, folds, groups)
        results[key] = {"cfg": cfg, "grouped": ga, "k2": k2}
        print(f"\n[{key}] {time.time()-t1:.0f}s grouped overall={ga['overall']:.4f} "
              f"per-fold={[round(v, 4) for v in ga['per_fold'].values()]}", flush=True)
        print(f"[{key}] k2 mean={k2['mean']:.4f} CI95=[{k2['ci95'][0]:.4f},{k2['ci95'][1]:.4f}] "
              f"per-fold={[round(v, 4) for v in k2['per_fold'].values()]}", flush=True)

    best_key = max(results, key=lambda k: results[k]["grouped"]["overall"])
    best_cfg = results[best_key]["cfg"]
    P_best = np.load(CODE / f"night_clean_plus3_{best_key}_oof.npy")
    np.save(CODE / "night_clean_plus3_oof.npy", P_best)
    print(f"\nBEST clean+3 config by grouped BA: {best_key} {best_cfg} "
          f"grouped={results[best_key]['grouped']['overall']:.4f}", flush=True)

    fam_rec, per_class = per_family_recall(P_best, y)
    print("\n== per-family recall (best clean+3) ==", flush=True)
    for f, r in fam_rec.items():
        print(f"  {f:8s} {r:.4f}", flush=True)
    print("  worst classes:", sorted(per_class.items(), key=lambda kv: kv[1])[:5], flush=True)
    print("  GLM classes:", {c: per_class[c] for c in ["glm-5.3", "glm-5.3-flash"]}, flush=True)

    logP = np.log(np.clip(P_best, 1e-12, 1))
    f2 = {}
    print("\n== F2-style corr vs stack OOF log-probs ==", flush=True)
    for name, z in Z.items():
        c = float(np.corrcoef(z.ravel(), logP.ravel())[0, 1])
        f2[name] = c
        flag = "  <-- REDUNDANT >0.88" if c > 0.88 else ""
        print(f"  {name:22s} {c:.4f}{flag}", flush=True)

    meta = {
        "classes": CLASSES, "n": n, "n_prompts": 150,
        "folds": "same seed-0 grouped folds as phases 1-2",
        "signals": [k for k, _, _ in CLEAN_SIGNALS + PLUS3] + ["tfidf_word_char_logreg"],
        "f1": "6 LoRA signals F1-PASS (phase 2); s421/s434/pb115 F1-PASS "
              "(phase 3a, worst outer-fold acc 0.293/0.117/0.267)",
        "single_signal_grouped_ba": single,
        "configs": results,
        "best_key": best_key, "best_cfg": list(best_cfg),
        "per_family_recall_best": fam_rec, "per_class_recall_best": per_class,
        "f2_corr_vs_stack": f2,
        "references": {
            "clean_stack_grouped": 0.6024, "clean_stack_k2": 0.6048,
            "phase1_20signal_grouped": 0.8540, "baseline_cv_to_beat": 0.751648,
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(CODE / "night_clean_plus3_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"\nDONE in {time.time()-t0:.0f}s. Meta -> {CODE/'night_clean_plus3_meta.json'}", flush=True)
    return meta


if __name__ == "__main__":
    main()
