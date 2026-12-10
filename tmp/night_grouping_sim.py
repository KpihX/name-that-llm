#!/usr/bin/env python3
"""Grouping simulation for the clean+3 stack (Name That LLM) — X-machine version.

Runs on an X machine (CPU only, no GPU needed). Protocol (decided 2026-12-10):
  1. Hide prompt_id on train, infer groups by TF-IDF clustering k=100
     (word 1-2gram TF-IDF, MiniBatchKMeans, seed 0 — same recipe as v43).
  2. Measure fidelity of inferred groups vs true prompt groups
     (ARI, NMI, purity, pairwise precision/recall/F1).
  3. Re-score the clean+3 stack with inferred groups instead of true prompt_id:
     the 4 group-centered signals (fivefold_center, s7_center, s421, s434)
     are rebuilt by group-mean subtraction of their PLAIN counterparts using
     the INFERRED clusters. All other signals (utkarsh, dariush,
     tokattn_debl23, fivefold_plain, TF-IDF) are used unchanged — they carry
     no group centering in their construction.
  4. Two HGB scorings (config i200_l31, same seed-0 prompt-grouped folds):
     (a) RETRAIN: fit + predict on inferred-centered features.
     (b) MISMATCH: fit on true-centered features, predict test rows with
         inferred-centered features — this is the real test-time scenario
         (notebook trains on train with true prompt_id, applies to test
         with inferred groups). Baseline P_true is also recomputed as a
         sanity check (expected grouped BA 0.6650).
  Folds stay the true prompt-grouped seed-0 folds in all variants, to isolate
  the centering effect (only the centering uses inferred groups).

CAVEAT (found 2026-12-10, local check + repo AGENTS.md exp62/65b): the stored
*_center files are NOT reproduced by group-mean subtraction of the stored
plain files (fivefold: corr 0.916, max |diff| 8.5), because the repo's
centering happens UPSTREAM, on the features (Qwen3-8B embeddings), before
the readout — the *_center OOFs are readouts applied to group-centered
features, not centered logits. They therefore cannot be reconstructed from
plain OOFs. The inferred-centered BAs below use logit-space group-mean
subtraction as the operational approximation of centering (the v52 design's
definition). The fidelity metrics (step 2) are the primary result; the
re-scored BAs measure the effect of inferred grouping under that
approximation. A variant (c) TRUE-RECENTERED is also reported: plain
signals re-centered with TRUE groups, to quantify how much of the
stored-center effect the group-mean-subtraction definition captures.

Inputs: train.csv (id, prompt_id, text, model) + OOF .npy files under
<repo>/assets/outputs. Outputs: metrics JSON + short .md report in --out.
Prints SIM-DONE on completion. No Kaggle call, no commit, no SSH.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score,
                             normalized_mutual_info_score)
from sklearn.metrics.cluster import contingency_matrix

CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
K = 18
FAMILIES = {
    "Claude": [0, 1, 2, 3, 4], "Gemini": [5, 6, 7, 8], "GLM": [9, 10],
    "GPT": [11, 12, 13, 14, 15], "Kimi": [16], "Qwen": [17],
}
# (name, stored-centered file, kind, plain file for re-centering)
CENTERED = [
    ("lora_fivefold_center", "lora_fivefold_center_oof.npy", "logits",
     "lora_fivefold_plain_oof.npy"),
    ("lora_s7_center", "lora_s7_center_oof.npy", "logits",
     "lora_s7_plain_oof.npy"),
    ("s421", "421_centered_oof.npy", "logprob", "421_uncentered_oof.npy"),
    ("s434", "434_centered_oof.npy", "logprob", "434_uncentered_oof.npy"),
]
# signals used as-is (no group centering in their construction)
ASIS = [
    ("lora_utkarsh", "lora_utkarsh_oof.npy", "logits"),
    ("lora_dariush", "lora_dariush_oof.npy", "logits"),
    ("lora_tokattn_debl23", "lora_tokattn_debl23_oof.npy", "prob"),
    ("lora_fivefold_plain", "lora_fivefold_plain_oof.npy", "logits"),
]
TFIDF_OOF = "night_clean_tfidf_oof.npy"


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def group_center(P, labels):
    """Subtract the per-group mean (per class column)."""
    R = P.copy()
    for lab in np.unique(labels):
        m = labels == lab
        R[m] = P[m] - P[m].mean(0, keepdims=True)
    return R


def load_signal(path, kind, n, name=""):
    a = np.asarray(np.load(path, allow_pickle=False), dtype=float)
    assert a.shape == (n, K), f"{name}: shape {a.shape} != {(n, K)}"
    assert np.isfinite(a).all(), f"{name}: non-finite values"
    if kind == "prob":
        assert a.min() >= -1e-9 and a.max() <= 1 + 1e-9, f"{name}: not probs"
        a = np.log(np.clip(a, 1e-12, 1))
    elif kind == "logits" and a.min() >= 0 and a.max() <= 1 \
            and np.allclose(a.sum(1), 1, atol=0.02):
        # stored as probabilities despite the label: convert to log
        print(f"  [warn] {name} looks like probs, log-converting", flush=True)
        a = np.log(np.clip(a, 1e-12, 1))
    return normz(a), a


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
    per_fold = {f: float(balanced_accuracy_score(y[folds == f],
                                                 P[folds == f].argmax(1)))
                for f in range(5)}
    return {"per_fold": per_fold,
            "overall": float(balanced_accuracy_score(y, P.argmax(1)))}


def hgb(max_iter=200, leaves=31, l2=1.0, lr=0.1):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, max_leaf_nodes=leaves, l2_regularization=l2,
        learning_rate=lr, early_stopping=False, random_state=0)


def fidelity(true, pred):
    n = len(true)
    cont = contingency_matrix(true, pred)
    ari = float(adjusted_rand_score(true, pred))
    nmi = float(normalized_mutual_info_score(true, pred))
    purity = float(cont.max(axis=0).sum() / n)
    from math import comb
    tp = float(sum(comb(int(c), 2) for c in cont.ravel()))
    same_true = float(sum(comb(int(c), 2) for c in cont.sum(axis=1)))
    same_pred = float(sum(comb(int(c), 2) for c in cont.sum(axis=0)))
    prec = tp / same_pred if same_pred else 0.0
    rec = tp / same_true if same_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"ari": ari, "nmi": nmi, "purity": purity,
            "pairwise_precision": float(prec),
            "pairwise_recall": float(rec), "pairwise_f1": float(f1),
            "n_true_groups": int(len(set(true.tolist()))),
            "n_inferred_clusters": int(len(set(pred.tolist()))),
            "inferred_cluster_sizes": {
                "min": int(np.bincount(pred).min()),
                "max": int(np.bincount(pred).max()),
                "mean": float(np.bincount(pred).mean()),
                "n_singletons": int((np.bincount(pred) == 1).sum())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True,
                    help="repo root containing assets/outputs/*.npy")
    ap.add_argument("--train", default=None,
                    help="train.csv path (default: <repo>/assets/inputs/train.csv, "
                         "then <repo>/resources/name-that-llm/train.csv, "
                         "then /tmp/ntl-night/sim/train.csv)")
    ap.add_argument("--k", type=int, default=100, help="n inferred clusters")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()
    t0 = time.time()
    repo = Path(args.repo)
    outd = Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    code = repo / "assets" / "outputs"

    train_path = None
    cands = ([Path(args.train)] if args.train else []) + [
        repo / "assets" / "inputs" / "train.csv",
        repo / "resources" / "name-that-llm" / "train.csv",
        Path("/tmp/ntl-night/sim/train.csv"),
        Path.home() / "train.csv",
    ]
    for c in cands:
        if c is not None and c.exists():
            train_path = c
            break
    assert train_path is not None, f"train.csv not found; tried {cands}"
    print(f"[sim] train={train_path} repo={repo} k={args.k}", flush=True)
    train = pd.read_csv(train_path)
    y = np.array([CLASSES.index(m) for m in train["model"]])
    true_groups = train["prompt_id"].values
    n = len(train)
    assert n == 2699 and len(set(true_groups.tolist())) == 150, \
        f"n={n} n_prompts={len(set(true_groups.tolist()))}"
    folds = make_folds(true_groups, seed=0)

    # ---- 1. infer groups: TF-IDF k=100 (v43 recipe) ----
    t1 = time.time()
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                          max_features=50000, sublinear_tf=True, min_df=2)
    Xtf = vec.fit_transform(train["text"].astype(str))
    print(f"[sim] tfidf {Xtf.shape} in {time.time()-t1:.0f}s", flush=True)
    km = MiniBatchKMeans(n_clusters=args.k, random_state=0, batch_size=512,
                         n_init=3, max_iter=100)
    inf = km.fit_predict(Xtf)
    np.save(outd / "inferred_labels_k100.npy", inf)
    fid = fidelity(true_groups, inf)
    print(f"[sim] fidelity ARI={fid['ari']:.4f} NMI={fid['nmi']:.4f} "
          f"purity={fid['purity']:.4f} pairP={fid['pairwise_precision']:.4f} "
          f"pairR={fid['pairwise_recall']:.4f} pairF1={fid['pairwise_f1']:.4f} "
          f"({time.time()-t1:.0f}s)", flush=True)

    # ---- 2. signals ----
    Z_true, Z_inf, Z_recentered_true = {}, {}, {}
    raw_plain, raw_center = {}, {}
    single = {}
    for name, cfile, kind, pfile in CENTERED:
        _, c_raw = load_signal(code / cfile, kind, n, name)
        _, p_raw = load_signal(code / pfile, kind, n, name + "_plain")
        raw_center[name] = c_raw
        raw_plain[name] = p_raw
        # single-signal BA on the raw arrays (argmax), like phase 3
        single[name] = {
            "plain": float(balanced_accuracy_score(y, p_raw.argmax(1))),
            "stored_center": float(balanced_accuracy_score(y, c_raw.argmax(1))),
            "recentered_true": float(balanced_accuracy_score(
                y, group_center(p_raw, true_groups).argmax(1))),
            "recentered_inferred": float(balanced_accuracy_score(
                y, group_center(p_raw, inf).argmax(1))),
        }
        Z_true[name] = normz(c_raw)
        Z_inf[name] = normz(group_center(p_raw, inf))
        Z_recentered_true[name] = normz(group_center(p_raw, true_groups))
        print(f"[sim] single {name:22s} plain={single[name]['plain']:.4f} "
              f"stored={single[name]['stored_center']:.4f} "
              f"recent-true={single[name]['recentered_true']:.4f} "
              f"recent-inf={single[name]['recentered_inferred']:.4f}",
              flush=True)
    for name, cfile, kind in ASIS:
        Z, _ = load_signal(code / cfile, kind, n, name)
        Z_true[name] = Z_inf[name] = Z_recentered_true[name] = Z
    Zt, _ = load_signal(code / TFIDF_OOF, "prob", n, "tfidf") \
        if False else (None, None)
    P_tfidf = np.load(code / TFIDF_OOF).astype(float)
    assert P_tfidf.shape == (n, K)
    Z_tfidf = normz(np.log(np.clip(P_tfidf, 1e-12, 1)))

    order = [c[0] for c in CENTERED] + [a[0] for a in ASIS]

    def build(Z):
        return np.concatenate([Z[k] for k in order] + [Z_tfidf], axis=1)

    X_true = build(Z_true)
    X_inf = build(Z_inf)
    X_rect = build(Z_recentered_true)
    print(f"[sim] X shapes {X_true.shape} (10 signals x 18 + tfidf)", flush=True)

    # ---- 3. HGB scorings, i200_l31 ----
    results = {}

    def run_variant(Xtr, Xte, key):
        t2 = time.time()
        P = np.zeros((n, K))
        for f in range(5):
            tr, te = folds != f, folds == f
            m = hgb()
            m.fit(Xtr[tr], y[tr])
            P[te] = m.predict_proba(Xte[te])
        ga = grouped_argmax(P, y, folds)
        k2 = k2_score(P, y, folds, true_groups)
        results[key] = {"grouped": ga, "k2": k2}
        print(f"[sim] [{key}] {time.time()-t2:.0f}s grouped={ga['overall']:.4f} "
              f"per-fold={[round(v, 4) for v in ga['per_fold'].values()]} "
              f"k2={k2['mean']:.4f} CI95=[{k2['ci95'][0]:.4f},{k2['ci95'][1]:.4f}]",
              flush=True)
        return P

    P_true = run_variant(X_true, X_true, "true_centered_baseline")
    P_mis = run_variant(X_true, X_inf, "mismatch_train-true_test-inferred")
    P_ret = run_variant(X_inf, X_inf, "retrain_inferred")
    P_rect = run_variant(X_rect, X_rect, "recentered_true_formula-check")
    np.save(outd / "oof_mismatch.npy", P_mis)
    np.save(outd / "oof_retrain_inferred.npy", P_ret)

    fam_true, cls_true = {}, {}
    pred = P_mis.argmax(1)
    for fname, cls in FAMILIES.items():
        m = np.isin(y, cls)
        fam_true[fname] = float((pred[m] == y[m]).mean())

    metrics = {
        "protocol": "hide prompt_id, TF-IDF word 1-2gram + MiniBatchKMeans k=100 "
                    "seed 0; HGB i200_l31, seed-0 prompt-grouped folds",
        "reference_grouped_ba_true_groups": 0.6650,
        "fidelity": fid,
        "single_signal_ba": single,
        "stack_grouped_ba": {k: v["grouped"]["overall"]
                             for k, v in results.items()},
        "stack_k2_mean": {k: v["k2"]["mean"] for k, v in results.items()},
        "stack_grouped_per_fold": {k: v["grouped"]["per_fold"]
                                   for k, v in results.items()},
        "per_family_recall_mismatch": fam_true,
        "runtime_s": round(time.time() - t0, 1),
        "caveat": "stored *_center files are readouts applied to "
                  "group-centered FEATURES (repo exp62/65b), not centered "
                  "logits, so they are NOT reproduced by group-mean "
                  "subtraction of plain files (fivefold corr 0.916); "
                  "inferred-centered BAs use logit-space group-mean "
                  "subtraction as the operational approximation.",
        "prior_art": "repo exp73 (TF-IDF inferred groups, Hungarian 0.6438 "
                     "vs oracle 0.6786), exp96-99 (inferred groups on 2699 "
                     "max 0.7557, under 0.765), exp110 (cross-fitted "
                     "inferred groups outer0 0.782 / outer1 0.722 / outer2 "
                     "0.765 / outer3 0.743). This sim is the first test of "
                     "inferred grouping for the clean+3 HGB stack's CENTERED "
                     "signals (0.6650 baseline), not for Hungarian assignment.",
    }
    (outd / "grouping_sim_metrics.json").write_text(json.dumps(metrics, indent=2))
    base = results["true_centered_baseline"]["grouped"]["overall"]
    mis = results["mismatch_train-true_test-inferred"]["grouped"]["overall"]
    ret = results["retrain_inferred"]["grouped"]["overall"]
    verdict = ("GO" if mis >= base - 0.02 else
               "CONDITIONAL" if ret >= base - 0.02 else "NO-GO")
    report = f"""# Simulation de regroupement test — stack propre +3 (sans prompt_id)

Date : 2026-12-10 (nuit, avant fermeture 07:30). Protocole : prompt_id caché
sur le train, groupes inférés par TF-IDF word 1-2gram + MiniBatchKMeans k=100
(seed 0, recette v43). HGB i200_l31, folds groupés seed 0 (identiques partout,
seul le centrage utilise les groupes inférés).

## Fidélité du regroupement (vs 150 vrais prompts)
- ARI = {fid['ari']:.4f} ; NMI = {fid['nmi']:.4f} ; pureté = {fid['purity']:.4f}
- Paires : précision = {fid['pairwise_precision']:.4f} ; rappel = {fid['pairwise_recall']:.4f} ; F1 = {fid['pairwise_f1']:.4f}
- Clusters inférés : {fid['n_inferred_clusters']}, taille min {fid['inferred_cluster_sizes']['min']}, max {fid['inferred_cluster_sizes']['max']}, moyenne {fid['inferred_cluster_sizes']['mean']:.1f}, singletons {fid['inferred_cluster_sizes']['n_singletons']}

## Stack propre +3, balanced accuracy groupée
- Référence (vrais groupes) : {base:.4f} (attendu 0,6650)
- MISMATCH train-vrai / test-inféré (cas réel au test) : {mis:.4f} (delta {mis-base:+.4f})
- RETRAIN tout-inféré : {ret:.4f} (delta {ret-base:+.4f})
- Contrôle formule (re-centrage vrai) : {results['recentered_true_formula-check']['grouped']['overall']:.4f}
- k2 : baseline {results['true_centered_baseline']['k2']['mean']:.4f} ; mismatch {results['mismatch_train-true_test-inferred']['k2']['mean']:.4f} ; retrain {results['retrain_inferred']['k2']['mean']:.4f}

## Verdict centrage sans prompt_id : {verdict}
- GO si le mismatch tient à moins de 0,02 de la référence ; CONDITIONAL si seul
  le retrain tient (il faudrait alors entraîner le stack sur groupes inférés) ;
  NO-GO sinon. Rappel : la barre de soumission reste 0,7516 — le stack propre
  +3 est à 0,6650 même avec les vrais groupes, donc ce verdict ne porte que
  sur la faisabilité du centrage, pas sur la soumission.
- Caveat : les fichiers *_center stockés ne sont pas reproduits exactement
  par soustraction de la moyenne de groupe des fichiers plain (fivefold :
  corr 0,916). Les BA inférées utilisent la définition « soustraction de la
  moyenne de groupe » du design v52.

Métriques JSON : grouping_sim_metrics.json. Durée : {metrics['runtime_s']} s.
"""
    (outd / "night_grouping_sim_report.md").write_text(report)
    print(report, flush=True)
    print("SIM-DONE", flush=True)


if __name__ == "__main__":
    main()
