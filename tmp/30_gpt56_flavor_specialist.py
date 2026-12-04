#!/usr/bin/env python3
"""30_gpt56_flavor_specialist.py - 3-way specialist for the gpt-5.6 flavor trio.

Target: luna/sol/terra - the largest residual confusion cluster (~528 mutual
confusions after calibration), where calibration actively hurts specific pairs
(sol->luna, terra->luna). Build a dedicated discriminative model trained ONLY
on official+pool+external rows of those 3 classes (deduped vs matched-clean),
tune with a prompt-grouped internal split (120/30 official prompts), then test
whether an override / soft blend of the calibrated probs improves matched-clean
balanced accuracy. Use a stratified A/B split of matched-clean for stability
(tune on A -> eval on B, and vice versa); only keep a stable gain.

READ-ONLY on all inputs. Only writes its own artifacts:
  assets/outputs/probs_gpt56_specialist_matched.npy
  assets/outputs/gpt56_specialist_meta.json
  (log via shell tee: tmp/30_gpt56_flavor_specialist.log)

Run: uv run python tmp/30_gpt56_flavor_specialist.py 2>&1 | tee tmp/30_gpt56_flavor_specialist.log
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
TRIO = ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
BASELINE_BA_REF = 0.847966
SEED = 2026
EPS = 1e-12

FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could will "
    "would shall should may might must not no nor all any some each every both either neither "
    "other another such only also just very too more most less least here there when where "
    "why how what whether then now still yet even much many few little".split()
)


def sec(title: str) -> None:
    print("\n" + "=" * 82)
    print(title)
    print("=" * 82)


def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda mo: "X" if mo.group(0)[0].isupper() else "x", text)


def function_view(text: str) -> str:
    return " ".join(
        t.lower() if t.lower() in FUNCTION_WORDS or not t.isalnum() else "CONTENT"
        for t in re.findall(r"\w+|[^\w\s]", text)
    )


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


# ---------------------------------------------------------------------------
sec("0. SETUP")
official = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
pool = pool[~pool["flag_train_prompt_regen"].astype(bool)].copy()
matched = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")

ext1 = pd.read_csv(ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv")[["text", "model"]]
ext2 = pd.read_csv(ROOT / "assets/inputs/external/passages.csv").rename(
    columns={"served_model": "model"}
)[["text", "model"]]
ext3 = pd.read_csv(ROOT / "assets/inputs/external/ntl_gpt_passages.csv")[["text", "model"]]
external = pd.concat([ext1, ext2, ext3], ignore_index=True)
# external CSVs carry prompt_id in the raw files but we kept only text/model;
# use a synthetic per-row prompt key (external is always in tuning-train anyway).
external["prompt_id"] = external.index.astype(str)
name_map = {
    "openai/gpt-5.5": "gpt-5.5",
    "openai/gpt-5.6-luna": "gpt-5.6-luna",
    "openai/gpt-5.6-sol": "gpt-5.6-sol",
    "openai/gpt-5.6-terra": "gpt-5.6-terra",
    "openai/gpt-6-astra": "gpt-6-astra",
    "google/gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
    "google/gemini-3.6-flash": "gemini-3.6-flash",
    "google/gemini-3.7-flash": "gemini-3.7-flash",
    "google/gemini-3.8-flash": "gemini-3.8-flash",
    "z-ai/glm-5.3": "glm-5.3",
    "z-ai/glm-5.3-flash": "glm-5.3-flash",
    "moonshotai/kimi-k3": "kimi-k3",
    "qwen/qwen3.8-max": "qwen3.8-max",
    "qwen/qwen3.8-max-prime": "qwen3.8-max",
    "qwen/qwen3.8-max-0902": "qwen3.8-max",
}
external["model"] = external["model"].map(name_map).fillna(external["model"])

le = LabelEncoder().fit(official["model"])
CLASSES = list(le.classes_)
trio_idx = [int(np.where(np.array(CLASSES) == t)[0][0]) for t in TRIO]
y = le.transform(matched["model"].tolist())
CAL = np.load(OUT / "probs_best_calibrated_matched.npy")
assert CAL.shape == (len(y), 18), (CAL.shape, len(y))
cal_pred = CAL.argmax(1)
base_ba = float(balanced_accuracy_score(y, cal_pred))
print(
    f"official={len(official)} pool(filtered)={len(pool)} external={len(external)} matched={len(matched)}"
)
print(f"trio global indices={trio_idx} classes={CLASSES}")
print(f"calibrated baseline BA (recomputed)={base_ba:.6f} reference={BASELINE_BA_REF}")

# ---------------------------------------------------------------------------
sec("1. BUILD TRIO TRAINING SET + DEDUP VS MATCHED-CLEAN")
matched_exact = set(matched["text"].astype(str).tolist())
matched_norm = set(norm_ws(t) for t in matched["text"].tolist())
print(f"matched exact texts={len(matched_exact)} whitespace-normalized texts={len(matched_norm)}")


def build_source(df, name, pcol):
    """Filter to trio, dedup vs matched-clean (exact then ws-normalized), attach namespaced prompt group."""
    d = df[df["model"].isin(TRIO)].copy()
    d["text"] = d["text"].astype(str)
    n0 = len(d)
    m_exact = d["text"].isin(matched_exact).to_numpy()
    d = d[~m_exact].copy()
    n1 = len(d)
    m_norm = d["text"].map(lambda t: norm_ws(t) in matched_norm).to_numpy()
    d = d[~m_norm].copy()
    n2 = len(d)
    d["source"] = name
    d["pgroup"] = name + "::" + d[pcol].astype(str)
    rec = dict(
        source=name,
        trio_rows_start=n0,
        drop_exact=int(n0 - n1),
        drop_ws_normalized=int(n1 - n2),
        kept=n2,
    )
    print(f"  {name:<9} trio={n0:>6}  drop_exact={n0 - n1:>4}  drop_ws={n1 - n2:>4}  kept={n2:>6}")
    return d, rec


d_off, rec_off = build_source(official, "official", "prompt_id")
d_pool, rec_pool = build_source(pool, "pool", "prompt_group")
d_ext, rec_ext = build_source(external, "external", "prompt_id")
dedup = dict(
    official=rec_off,
    pool=rec_pool,
    external=rec_ext,
    total_kept=int(len(d_off) + len(d_pool) + len(d_ext)),
)
train_all = pd.concat([d_off, d_pool, d_ext], ignore_index=True)
trio_le = LabelEncoder().fit(TRIO)  # 0=luna, 1=sol, 2=terra (alphabetical)
y_all = trio_le.transform(train_all["model"].tolist())
print(
    f"total trio training rows (deduped)={len(train_all)}  per class="
    f"{pd.Series(train_all['model']).value_counts().to_dict()}"
)

# ---------------------------------------------------------------------------
sec("2. FEATURE CONSTRUCTION (char / word / shape / function TF-IDF)")
CONFIGS = {
    "char_word": dict(use=("char", "word"), w=dict(char=1.0, word=1.0, shape=0.0, func=0.0)),
    "all4": dict(
        use=("char", "word", "shape", "func"), w=dict(char=1.0, word=1.0, shape=1.0, func=1.0)
    ),
    "char_word_shape": dict(
        use=("char", "word", "shape"), w=dict(char=1.0, word=1.0, shape=0.5, func=0.0)
    ),
}


class Featurizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.vecs = {
            "char": TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=20000,
                sublinear_tf=True,
            ),
            "word": TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
            ),
            "shape": TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=10000,
                sublinear_tf=True,
            ),
            "func": TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True
            ),
        }

    def _prep(self, texts, view):
        if view == "shape":
            return [shape_view(t) for t in texts]
        if view == "func":
            return [function_view(t) for t in texts]
        return list(texts)

    def fit_transform(self, texts):
        parts = []
        for v in self.cfg["use"]:
            Xv = self.vecs[v].fit_transform(self._prep(texts, v))
            parts.append(Xv * self.cfg["w"][v])
        return hstack(parts, format="csr")

    def transform(self, texts):
        parts = []
        for v in self.cfg["use"]:
            Xv = self.vecs[v].transform(self._prep(texts, v))
            parts.append(Xv * self.cfg["w"][v])
        return hstack(parts, format="csr")


def make_clf(kind):
    if kind == "LR_C1":
        return LogisticRegression(C=1.0, max_iter=300, tol=1e-3, random_state=SEED, n_jobs=-1)
    if kind == "LR_C10":
        return LogisticRegression(C=10.0, max_iter=300, tol=1e-3, random_state=SEED, n_jobs=-1)
    if kind == "SGD_mh":
        return SGDClassifier(
            loss="modified_huber", alpha=1e-4, max_iter=20, tol=1e-3, random_state=SEED, n_jobs=-1
        )
    raise ValueError(kind)


# ---------------------------------------------------------------------------
sec("3. PROMPT-GROUPED INTERNAL SPLIT (120/30 official prompts) + TUNING")
# Use official prompt_id for the 120/30 split; pool/external always in tuning-train.
off_prompts = np.array(sorted(d_off["prompt_id"].astype(str).unique()))
rng = np.random.default_rng(SEED)
val_prompts = set(rng.choice(off_prompts, size=30, replace=False))
val_off = d_off[d_off["prompt_id"].astype(str).isin(val_prompts)]
tr_off = d_off[~d_off["prompt_id"].astype(str).isin(val_prompts)]
tune_train = pd.concat([tr_off, d_pool, d_ext], ignore_index=True)
print(
    f"official prompts total={len(off_prompts)} train={tr_off['prompt_id'].nunique()} "
    f"val(held-out)={len(val_prompts)} (never used in tuning fit)"
)
print(f"tuning train rows={len(tune_train)}  tuning val rows(official 30 prompts)={len(val_off)}")

Xtr_text = tune_train["text"].tolist()
ytr = trio_le.transform(tune_train["model"].tolist())
yval = trio_le.transform(val_off["model"].tolist())

results = []
best = None
for cname, cfg in CONFIGS.items():
    fz = Featurizer(cfg)
    Xtr = fz.fit_transform(Xtr_text)
    Xval = fz.transform(val_off["text"].tolist())
    print(f"  features[{cname}] shape={Xtr.shape}")
    for kind in ("LR_C1", "LR_C10", "SGD_mh"):
        clf = make_clf(kind)
        clf.fit(Xtr, ytr)
        pv = clf.predict_proba(Xval)
        acc = float((pv.argmax(1) == yval).mean())
        ba = float(balanced_accuracy_score(yval, pv.argmax(1)))
        rec = dict(config=cname, clf=kind, val_acc=acc, val_ba=ba)
        results.append(rec)
        print(f"    {cname:<16} {kind:<7} val_acc={acc:.4f} val_ba={ba:.4f}")
        if best is None or ba > best["val_ba"]:
            best = rec

print(f"BEST tuning config: {best}")
tuning = dict(
    split="120/30 official prompts",
    val_prompts=sorted(val_prompts),
    tune_train_rows=int(len(tune_train)),
    tune_val_rows=int(len(val_off)),
    grid=results,
    best=best,
)

# ---------------------------------------------------------------------------
sec("4. REFIT BEST ON ALL TRIO ROWS -> SPECIALIST PROBS ON MATCHED-CLEAN")
best_cfg = CONFIGS[best["config"]]
fz_final = Featurizer(best_cfg)
Xall = fz_final.fit_transform(train_all["text"].tolist())
print(f"final feature matrix: {Xall.shape}")
clf_final = make_clf(best["clf"])
clf_final.fit(Xall, y_all)
Xmat = fz_final.transform(matched["text"].tolist())
p_spec = clf_final.predict_proba(Xmat)  # (n,3) columns = [luna, sol, terra]
assert p_spec.shape == (len(y), 3)

# safety: class column order from trio_le
assert list(trio_le.classes_) == TRIO

# ---------------------------------------------------------------------------
sec("5. SPECIALIST ACCURACY + OVERRIDE / BLEND CONSTRUCTION")
spec_pred_global = np.array([trio_idx[k] for k in p_spec.argmax(1)])
mask_true_trio = np.isin(y, trio_idx)
mask_cal_trio = np.isin(cal_pred, trio_idx)
S = mask_true_trio | mask_cal_trio
print(
    f"rows: true-in-trio={mask_true_trio.sum()}  cal-top1-in-trio={mask_cal_trio.sum()}  "
    f"S(union)={S.sum()}"
)

spec_acc_true = float((spec_pred_global[mask_true_trio] == y[mask_true_trio]).mean())
spec_acc_caltrio = float((spec_pred_global[mask_cal_trio] == cal_pred[mask_cal_trio]).mean())
spec_acc_S = float((spec_pred_global[S] == y[S]).mean())
cal_acc_true = float((cal_pred[mask_true_trio] == y[mask_true_trio]).mean())
print(
    f"specialist accuracy on TRUE-trio rows:  {spec_acc_true:.4f}  (calibrated: {cal_acc_true:.4f})"
)
print(f"specialist agreement with cal on cal-trio rows: {spec_acc_caltrio:.4f}")
print(f"specialist accuracy on S union rows: {spec_acc_S:.4f}")

# calibrated argmax accuracy restricted to rows where cal top1 is in trio & true is in trio
both = mask_cal_trio & mask_true_trio
print(
    f"rows where BOTH cal and true in trio: {both.sum()}  "
    f"cal acc={float((cal_pred[both] == y[both]).mean()):.4f}  "
    f"spec acc={float((spec_pred_global[both] == y[both]).mean()):.4f}"
)

# Expanded 18-col specialist distribution: only S rows carry trio mass.
EXP = np.zeros_like(CAL)
EXP[np.where(S)[0][:, None], np.array(trio_idx)[None, :]] = p_spec[S]
# rows outside S keep zero vector (blend then just rescales cal -> same argmax)


def policy_probs(name: str) -> np.ndarray:
    if name == "base":
        P = CAL.copy()
    elif name == "override_S":
        P = CAL.copy()
        P[S] = EXP[S]
    elif name == "override_caltrio":
        P = CAL.copy()
        P[mask_cal_trio] = EXP[mask_cal_trio]
    elif name.startswith("blend_"):
        w = float(name.split("_")[1])
        P = (1 - w) * CAL + w * EXP
    else:
        raise ValueError(name)
    rs = P.sum(1, keepdims=True)
    return np.divide(P, rs, out=np.zeros_like(P), where=rs > EPS)


GRID_W = [round(w, 2) for w in np.linspace(0.05, 1.0, 20)]
CANDIDATES = ["base", "override_S", "override_caltrio"] + [f"blend_{w:.2f}" for w in GRID_W]
PROBS = {name: policy_probs(name) for name in CANDIDATES}


def ba_on(P: np.ndarray, idx: np.ndarray) -> float:
    return float(balanced_accuracy_score(y[idx], P[idx].argmax(1)))


def tune_policy(idx):
    """Pick candidate maximizing BA on the given (tuning) split."""
    scores = {name: ba_on(P, idx) for name, P in PROBS.items()}
    best_name = max(scores, key=lambda k: scores[k])
    return best_name, scores


# ---------------------------------------------------------------------------
sec("6. STRATIFIED A/B SPLIT - STABILITY CHECK")
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
A_idx, B_idx = next(sss.split(np.zeros(len(y)), y))
print(f"A rows={len(A_idx)}  B rows={len(B_idx)}")
res = {}
for tune_name, tune_idx, eval_name, eval_idx in (
    ("A->B", A_idx, "B", B_idx),
    ("B->A", B_idx, "A", A_idx),
):
    sel, tune_scores = tune_policy(tune_idx)
    base_eval = ba_on(CAL, eval_idx)
    sel_eval = ba_on(PROBS[sel], eval_idx)
    delta = sel_eval - base_eval
    res[tune_name] = dict(
        tune_split=tune_name[0],
        eval_split=eval_name,
        selected=sel,
        selected_tune_ba=tune_scores[sel],
        baseline_eval_ba=base_eval,
        selected_eval_ba=sel_eval,
        eval_delta=delta,
        top_tune={
            k: v for k, v in sorted(tune_scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
        },
    )
    print(
        f"  tune {tune_name[0]} -> eval {eval_name}: selected={sel:<18} "
        f"eval BA base={base_eval:.6f} -> {sel_eval:.6f} (delta={delta:+.6f})"
    )
    print(
        f"    top tuning BA: "
        + ", ".join(f"{k}={v:.4f}" for k, v in res[tune_name]["top_tune"].items())
    )

stable = (res["A->B"]["eval_delta"] > 0) and (res["B->A"]["eval_delta"] > 0)
print(f"STABLE GAIN BOTH DIRECTIONS: {stable}")

# ---------------------------------------------------------------------------
sec("7. FINAL PROBS + FULL-SET REPORT")
if stable:
    # final policy = the one selected when tuning on A (B held out for verification);
    # if both directions selected the same candidate, use it directly.
    final_name = res["A->B"]["selected"]
    if res["A->B"]["selected"] == res["B->A"]["selected"]:
        final_note = "same candidate selected in both directions"
    else:
        final_note = (
            "A-selected policy (verified to improve on B); B-selected policy also improved on A"
        )
    final_probs = PROBS[final_name].copy()
else:
    final_name = "base"
    final_note = "no stable gain on both A/B directions - keep calibrated probs unchanged"
    final_probs = CAL.copy()

final_ba = float(balanced_accuracy_score(y, final_probs.argmax(1)))
final_acc = float((final_probs.argmax(1) == y).mean())
print(f"final policy={final_name} ({final_note})")
print(
    f"full matched-clean BA: {base_ba:.6f} -> {final_ba:.6f}  delta={final_ba - base_ba:+.6f}  "
    f"vs ref {BASELINE_BA_REF}: {final_ba - BASELINE_BA_REF:+.6f}"
)
print(f"full matched-clean accuracy: {(cal_pred == y).mean():.6f} -> {final_acc:.6f}")

# per-class recall delta for the trio and the rest
rec_before = np.bincount(y, weights=(cal_pred == y).astype(float), minlength=18) / np.bincount(
    y, minlength=18
)
rec_after = np.bincount(
    y, weights=(final_probs.argmax(1) == y).astype(float), minlength=18
) / np.bincount(y, minlength=18)
print(f"{'class':<26}{'rec_before':>11}{'rec_after':>11}{'delta':>9}")
for i, cn in enumerate(CLASSES):
    print(
        f"{cn:<26}{rec_before[i]:>11.4f}{rec_after[i]:>11.4f}{rec_after[i] - rec_before[i]:>+9.4f}"
    )


# residual trio mutual confusion before/after
def trio_mutual(pred):
    sub = np.bincount(
        y[mask_true_trio] * 3
        + np.array([trio_idx.index(int(p)) if p in trio_idx else -1 for p in pred[mask_true_trio]]),
        minlength=9,
    )
    sub = sub.reshape(3, 3) if len(sub) == 9 else None
    return sub


# simpler: count among true-trio rows how many are predicted to a *different* trio flavor
def trio_misclass(pred):
    pred_trio = np.isin(pred, trio_idx)
    return int((pred_trio[mask_true_trio] & (pred[mask_true_trio] != y[mask_true_trio])).sum())


print(
    f"true-trio rows predicted to a (different) trio flavor: "
    f"cal={trio_misclass(cal_pred)}  final={trio_misclass(final_probs.argmax(1))}"
)

# ---------------------------------------------------------------------------
sec("8. SAVE ARTIFACTS")
np.save(OUT / "probs_gpt56_specialist_matched.npy", final_probs)
meta = dict(
    task="3-way specialist for gpt-5.6 flavor trio",
    trio=TRIO,
    trio_global_indices=trio_idx,
    n_rows=int(len(y)),
    n_class=18,
    baseline_ba_reference=BASELINE_BA_REF,
    baseline_ba_recomputed=base_ba,
    seed=SEED,
    dedup=dedup,
    tuning=tuning,
    specialist_accuracy=dict(
        on_true_trio_rows=spec_acc_true,
        calibrated_on_true_trio_rows=cal_acc_true,
        on_cal_trio_rows_agreement=spec_acc_caltrio,
        on_S_union_rows=spec_acc_S,
        n_true_trio=int(mask_true_trio.sum()),
        n_cal_trio=int(mask_cal_trio.sum()),
        n_S_union=int(S.sum()),
        n_both=int(both.sum()),
        cal_acc_both=float((cal_pred[both] == y[both]).mean()),
        spec_acc_both=float((spec_pred_global[both] == y[both]).mean()),
    ),
    ab_split=res,
    stable=bool(stable),
    final=dict(
        policy=final_name,
        note=final_note,
        full_ba_before=base_ba,
        full_ba_after=final_ba,
        delta_full=final_ba - base_ba,
        delta_vs_reference=final_ba - BASELINE_BA_REF,
        full_acc_before=float((cal_pred == y).mean()),
        full_acc_after=final_acc,
        per_class_recall_before={CLASSES[i]: float(rec_before[i]) for i in range(18)},
        per_class_recall_after={CLASSES[i]: float(rec_after[i]) for i in range(18)},
        trio_misclass_before=trio_misclass(cal_pred),
        trio_misclass_after=trio_misclass(final_probs.argmax(1)),
    ),
    artifacts=dict(
        probs="assets/outputs/probs_gpt56_specialist_matched.npy",
        meta="assets/outputs/gpt56_specialist_meta.json",
        log="tmp/30_gpt56_flavor_specialist.log",
    ),
    recommendation=(
        "KEEP OVERRIDE/BLEND - stable gain on both A/B directions; consider integrating into final blend."
        if stable
        else "DO NOT override: no stable A/B gain. Specialist cannot reliably beat calibration on the trio; "
        "keep calibrated probs. Next: (1) try embedding-based specialist (bge/e5 cached) instead of "
        "TF-IDF, (2) target only sol/terra->luna pairs with a dedicated binary head, "
        "(3) re-examine pool/external label noise for the trio."
    ),
)
(OUT / "gpt56_specialist_meta.json").write_text(json.dumps(meta, indent=2, default=float))
print("Saved ->", OUT / "probs_gpt56_specialist_matched.npy")
print("Saved ->", OUT / "gpt56_specialist_meta.json")
print("\nRECOMMENDATION:", meta["recommendation"])
print("\nExperiment 30 complete.")
