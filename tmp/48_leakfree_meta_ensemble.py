"""48 — leak-free META-ENSEMBLE on the 539-row official prompt-disjoint holdout.

SAVED-PROBS ONLY. No retraining, no Kaggle push, no submission.

Combines every saved (539,18) leak-free probability artifact on the SAME
seed-42 30-prompt holdout used by exp33 / exp38 / exp40, then searches for a
stable simplex blend via (a) exhaustive subset grid and (b) SLSQP on a smooth
NLL surrogate. A blend is accepted ONLY if it beats the best single component
on BOTH stratified cross-halves (fit A -> eval B, fit B -> eval A).
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
IN = ROOT / "assets" / "inputs" / "name-that-llm"
LOG = ROOT / "tmp" / "48_leakfree_meta_ensemble.log"
META = OUT / "leakfree_ensemble_meta.json"
SAVE_PROBS = OUT / "probs_leakfree_ensemble_holdout.npy"

SEED = 42
TARGET = 0.765
NCLASS = 18
N_BOOT = 2000


def log(msg=""):
    print(msg, flush=True)


def ba(y, pred):
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    return float(np.mean(np.diag(cm) / np.maximum(cm.sum(axis=1), 1)))


def ba_batch(y, preds):
    """preds: (m,n) integer predictions -> (m,) BA values."""
    return np.array([ba(y, p) for p in preds])


def simplex_compositions(k, step):
    """All integer compositions of 1 into k parts, given grid step."""
    total = int(round(1.0 / step))
    res = []

    def rec(rem, cur):
        if len(cur) == k - 1:
            res.append(cur + [rem])
            return
        for v in range(rem + 1):
            rec(rem - v, cur + [v])

    rec(total, [])
    return np.asarray(res, dtype=np.float64) * step


# ---------------------------------------------------------------- 1. space
official = pd.read_csv(IN / "train.csv")
le = LabelEncoder().fit(official["model"])
labels = le.classes_.tolist()
assert len(labels) == NCLASS
y_off = le.transform(official["model"])
prompts = official["prompt_id"].to_numpy()
uniq = np.unique(prompts)
rng = np.random.default_rng(SEED)
perm = rng.permutation(uniq)
hold_prompts = set(perm[:30].tolist())
hold_idx = np.where(np.isin(prompts, list(hold_prompts)))[0]
y = y_off[hold_idx]
assert len(y) == 539

ref = json.load(open(OUT / "leakfree_official_meta.json"))
assert set(map(str, hold_prompts)) == set(map(str, ref["prompt_split"]["holdout_prompt_ids"]))

ds_ref = np.load(OUT / "linearsvc_decontam_probs.npz")
assert list(ds_ref["labels"]) == labels
assert np.array_equal(ds_ref["y_holdout"], y)
log("== ALIGNMENT ==")
log(f"canonical labels identical across artifacts: True (18, LabelEncoder alphabetical)")
log(
    f"holdout: {len(hold_prompts)} prompts / {len(y)} rows, seed {SEED}; prompt ids match exp33 meta: True"
)
log(
    f"y_holdout in exp40 npz == y_off[hold_idx]: True; class counts {np.bincount(y, minlength=18).tolist()}"
)

# ---------------------------------------------------------------- 2. discover
candidates = []  # (name, probs, provenance)


def add(name, p, prov):
    p = np.asarray(p, dtype=np.float64)
    ok_shape = p.shape == (539, NCLASS)
    rs = p.sum(axis=1) if p.ndim == 2 else np.array([np.nan])
    ok_sum = bool(np.all(np.isfinite(p)) and np.all((rs > 0.99) & (rs < 1.01)))
    status = "OK" if (ok_shape and ok_sum) else "REJECT"
    log(
        f"  [{status}] {name:52s} shape={p.shape} rowsum=[{rs.min():.6f},{rs.max():.6f}] BA={ba(y, p.argmax(1)) if ok_shape else float('nan'):.6f} :: {prov}"
    )
    if ok_shape and ok_sum:
        candidates.append((name, p, prov))


log("\n== CANDIDATE DISCOVERY (all subsetted to the SAME 539 rows) ==")
for stem in ["char", "word", "shape", "function", "combined", "calibrated_A", "calibrated_B"]:
    f = OUT / f"probs_leakfree_official_{stem}.npy"
    if f.exists():
        add(
            f"exp33_SGD_{stem}",
            np.load(f)[hold_idx],
            f"{f.name}[hold_idx] (zero official rows in train)",
        )

npz_configs = [
    (
        "linearsvc_decontam_probs.npz",
        "exp40_LSVC_apex_char_lowerF",
        "apex_char_lowerF (C=0.5 balanced, faithful)",
    ),
    (
        "linearsvc_decontam_probs__exp28_charwb_lowerF.npz",
        "exp40_LSVC_exp28_charwb_lowerF",
        "exp28_charwb_lowerF",
    ),
    (
        "linearsvc_decontam_probs__recon_charwb_lowerT.npz",
        "exp40_LSVC_recon_charwb_lowerT",
        "recon_charwb_lowerT",
    ),
]
for fn, name, prov in npz_configs:
    f = OUT / fn
    if f.exists():
        add(name, np.load(f)["probs_holdout"], f"{fn}['probs_holdout'] ({prov})")

f = OUT / "linearsvc_decontam_calibrated_holdout.npy"
if f.exists():
    add("exp40_LSVC_calibrated", np.load(f), f"{f.name} (matched-clean-calibrated apex config)")

# exp38 was reported to have crashed before writing its meta; include if present.
f = OUT / "honest_holdout_probs.npz"
if f.exists():
    d = np.load(f)
    key = "probs_holdout" if "probs_holdout" in d else list(d.keys())[0]
    add("exp38_honest_holdout", d[key], f"{f.name}['{key}']")

# exp46 / exp47 sibling artifacts: use only if they exist by run time.
missing = []
for fn, name, prov in [
    ("probs_knn_holdout.npy", "exp46_KNN", "saved kNN holdout probs (sibling)"),
    (
        "probs_llm_likelihood_holdout.npy",
        "exp47_LLM_likelihood",
        "saved likelihood holdout probs (sibling)",
    ),
]:
    f = OUT / fn
    if f.exists():
        add(name, np.load(f), f"{f.name} ({prov})")
    else:
        missing.append(fn)
        log(f"  [MISSING] {name:52s} {fn} -- skipped (artifact not present at run time)")

names = [c[0] for c in candidates]
P = np.stack([c[1] for c in candidates], axis=0)  # (K,539,18)
K = len(candidates)
log(f"\n{K} valid components discovered.")


# ---------------------------------------------------------------- 3. split
def stratified_split(seed):
    ia, ib = [], []
    for c in range(NCLASS):
        idx = np.where(y == c)[0]
        r = np.random.default_rng(seed + c).permutation(idx)
        h = len(idx) // 2
        ia.extend(r[:h].tolist())
        ib.extend(r[h:].tolist())
    return np.sort(np.asarray(ia)), np.sort(np.asarray(ib))


A, B = stratified_split(SEED)
assert len(A) + len(B) == 539 and not (set(A) & set(B))
log(f"stratified A/B split (seed {SEED}): |A|={len(A)} |B|={len(B)}, disjoint=True")

yA, yB = y[A], y[B]
singles_full = np.array([ba(y, P[k].argmax(1)) for k in range(K)])
singles_A = np.array([ba(yA, P[k][A].argmax(1)) for k in range(K)])
singles_B = np.array([ba(yB, P[k][B].argmax(1)) for k in range(K)])
best_k = int(np.argmax(singles_full))
base_full, base_A, base_B = singles_full[best_k], singles_A[best_k], singles_B[best_k]
base_A_strict, base_B_strict = float(singles_A.max()), float(singles_B.max())
strict_kA, strict_kB = int(np.argmax(singles_A)), int(np.argmax(singles_B))
log(f"best single by FULL: {names[best_k]} | full={base_full:.6f} A={base_A:.6f} B={base_B:.6f}")
log(
    f"best single on A: {names[strict_kA]}={base_A_strict:.6f} | on B: {names[strict_kB]}={base_B_strict:.6f}"
)
log(
    "STRICT acceptance = beat the best single ON EACH HALF (primary). "
    "LENIENT = beat the globally-best single on both halves (secondary, weaker)."
)

# ---------------------------------------------------------------- 4. search
# Pool: top 8 by single BA, plus any late-arriving sibling components (indices >= 13).
order = list(np.argsort(-singles_full))
pool = order[:8]
log(f"\nsearch pool ({len(pool)}): " + ", ".join(f"{names[i]}={singles_full[i]:.4f}" for i in pool))

results = []


log("\n== GRID SIMPLEX SEARCH (subsets size 2-4, step 0.1, prob + log space) ==")
for mode in ["prob", "log"]:
    if mode == "prob":
        Pm = P
    else:
        Pm = np.log(P + 1e-12)
        Pm = np.exp(Pm - Pm.max(axis=2, keepdims=True))
        Pm = Pm / Pm.sum(axis=2, keepdims=True)
    for size in [2, 3, 4]:
        W = simplex_compositions(size, 0.1)
        for sub in itertools.combinations(pool, size):
            Ps = Pm[np.asarray(sub)]
            mixes = np.einsum("mk,kij->mij", W, Ps, optimize=True)
            preds = mixes.argmax(axis=2)
            baA = ba_batch(yA, preds[:, A])
            baB = ba_batch(yB, preds[:, B])
            iA = int(np.argmax(baA))
            iB = int(np.argmax(baB))
            gA = float(baA[iB]) - base_A
            gB = float(baB[iA]) - base_B
            gsA = float(baA[iB]) - base_A_strict
            gsB = float(baB[iA]) - base_B_strict
            results.append(
                dict(
                    family=f"grid_{mode}_s{size}",
                    subset=[names[i] for i in sub],
                    subset_idx=list(sub),
                    wA=W[iA].tolist(),
                    wB=W[iB].tolist(),
                    fit_A_BA=float(baA[iA]),
                    fit_B_BA=float(baB[iB]),
                    cross_A=float(baA[iB]),
                    cross_B=float(baB[iA]),
                    gain_A=gA,
                    gain_B=gB,
                    worst_gain=min(gA, gB),
                    gain_A_strict=gsA,
                    gain_B_strict=gsB,
                    worst_gain_strict=min(gsA, gsB),
                    stable=(gA > 0 and gB > 0),
                    stable_strict=(gsA > 0 and gsB > 0),
                    full_avg=float(
                        ba(y, np.einsum("k,kij->ij", (W[iA] + W[iB]) / 2.0, Ps).argmax(1))
                    ),
                    full_wA=float(ba(y, np.einsum("k,kij->ij", W[iA], Ps).argmax(1))),
                    full_wB=float(ba(y, np.einsum("k,kij->ij", W[iB], Ps).argmax(1))),
                )
            )

log(f"grid evaluated {len(results)} (subset,weight-set) candidates.")


# SLSQP on a smooth NLL surrogate over the full component pool.
def fit_slsq(idx_half, y_half, comp_ids):
    Ps = P[np.asarray(comp_ids)][:, idx_half]  # (k,n,18)
    n = len(idx_half)
    k = len(comp_ids)

    def obj(w):
        mix = np.tensordot(w, Ps, axes=(0, 0))
        return -np.mean(np.log(mix[np.arange(n), y_half] + 1e-12))

    def jac(w):
        mix = np.tensordot(w, Ps, axes=(0, 0))
        fac = -1.0 / (mix[np.arange(n), y_half] + 1e-12)
        # grad_k = mean_i fac_i * Ps[k,i,y_i]
        sel = Ps[:, np.arange(n), y_half]  # (k,n)
        return (fac[None, :] * sel).mean(axis=1)

    w0 = np.ones(k) / k
    r = minimize(
        obj,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    return r.x / r.x.sum()


for comp_ids in [list(range(K)), pool]:
    wA = fit_slsq(A, yA, comp_ids)
    wB = fit_slsq(B, yB, comp_ids)
    Ps = P[np.asarray(comp_ids)]
    cross_B = ba(yB, np.einsum("k,kij->ij", wA, Ps)[B].argmax(1))
    cross_A = ba(yA, np.einsum("k,kij->ij", wB, Ps)[A].argmax(1))
    gA, gB = cross_A - base_A, cross_B - base_B
    gsA, gsB = cross_A - base_A_strict, cross_B - base_B_strict
    results.append(
        dict(
            family=f"slsqp_{'all' if len(comp_ids) == K else 'pool'}",
            subset=[names[i] for i in comp_ids],
            subset_idx=list(comp_ids),
            wA=wA.tolist(),
            wB=wB.tolist(),
            fit_A_BA=ba(yA, np.einsum("k,kij->ij", wA, Ps)[A].argmax(1)),
            fit_B_BA=ba(yB, np.einsum("k,kij->ij", wB, Ps)[B].argmax(1)),
            cross_A=cross_A,
            cross_B=cross_B,
            gain_A=gA,
            gain_B=gB,
            gain_A_strict=gsA,
            gain_B_strict=gsB,
            worst_gain_strict=min(gsA, gsB),
            worst_gain=min(gA, gB),
            stable=(gA > 0 and gB > 0),
            stable_strict=(gsA > 0 and gsB > 0),
            full_avg=ba(y, np.einsum("k,kij->ij", (wA + wB) / 2.0, Ps).argmax(1)),
            full_wA=ba(y, np.einsum("k,kij->ij", wA, Ps).argmax(1)),
            full_wB=ba(y, np.einsum("k,kij->ij", wB, Ps).argmax(1)),
        )
    )

stable_strict = [r for r in results if r["stable_strict"]]
stable_lenient = [r for r in results if r["stable"]]
stable_strict.sort(
    key=lambda r: (r["worst_gain_strict"], r["cross_A"] + r["cross_B"]), reverse=True
)
stable_lenient.sort(key=lambda r: (r["worst_gain"], r["cross_A"] + r["cross_B"]), reverse=True)
log(
    f"\nSTABLE candidates: strict={len(stable_strict)} lenient={len(stable_lenient)} / {len(results)}"
)
for r in (stable_strict or stable_lenient)[:10]:
    log(
        f"  {r['family']:20s} worst_gain_strict={r['worst_gain_strict']:+.6f} "
        f"lenient={r['worst_gain']:+.6f} crossA={r['cross_A']:.6f} crossB={r['cross_B']:.6f} "
        f"full={max(r['full_avg'], r['full_wA'], r['full_wB']):.6f} sub={r['subset']}"
    )

if stable_strict:
    best = stable_strict[0]
    criterion = "STRICT (beats best single on EACH half)"
elif stable_lenient:
    # Report, but label clearly: it does NOT beat the per-half-best single.
    results.sort(key=lambda r: (r["worst_gain"], r["cross_A"] + r["cross_B"]), reverse=True)
    best = stable_lenient[0]
    criterion = "LENIENT ONLY (beats globally-best single, NOT the per-half best) -- WEAK"
    log("!! NO STRICT-STABLE BLEND -- selected candidate passes only the WEAK criterion.")
else:
    results.sort(key=lambda r: (r["worst_gain_strict"], r["cross_A"] + r["cross_B"]), reverse=True)
    best = results[0]
    criterion = "NONE -- top unstable candidate shown for evidence only"
    log("!! NO STABLE BLEND FOUND -- reporting top UNSTABLE candidate for evidence only.")


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    return str(o)


log("\n== SELECTED BLEND ==")
log(
    json.dumps(
        {k: v for k, v in best.items() if k != "subset_idx"}, indent=1, default=_json_default
    )
)

# ---------------------------------------------------------------- 5. bootstrap
sub_idx = best["subset_idx"]
Ps = P[np.asarray(sub_idx)]
wA_ = np.asarray(best["wA"])
wB_ = np.asarray(best["wB"])
blend_full = np.einsum("k,kij->ij", (wA_ + wB_) / 2.0, Ps).argmax(1)
base_full_pred = P[best_k].argmax(1)
rb = np.random.default_rng(SEED)
deltas = np.empty(N_BOOT)
for b in range(N_BOOT):
    idx = rb.integers(0, 539, size=539)
    deltas[b] = ba(y[idx], blend_full[idx]) - ba(y[idx], base_full_pred[idx])
ci = np.percentile(deltas, [2.5, 97.5])
log("\n== BOOTSTRAP (2000 resamples, seed 42) ==")
log(
    f"delta blend - best single: mean={deltas.mean():+.6f} CI95=[{ci[0]:+.6f},{ci[1]:+.6f}] "
    f"point={ba(y, blend_full) - base_full:+.6f} frac_delta>0={float((deltas > 0).mean()):.4f}"
)

# ---------------------------------------------------------------- 6. multi-split robustness
# Re-fit the SAME selected subset from scratch on 5 independent stratified
# splits; a "stable" blend must improve both halves on every seed.
MULTI_SEEDS = [42, 7, 123, 2024, 999]
subW = simplex_compositions(len(sub_idx), 0.1)
multi = []
for sd in MULTI_SEEDS:
    As, Bs = stratified_split(sd)
    yAs, yBs = y[As], y[Bs]
    # best single per half on THIS split (all components, same holdout rows)
    sA = np.array([ba(yAs, P[k][As].argmax(1)) for k in range(K)])
    sB = np.array([ba(yBs, P[k][Bs].argmax(1)) for k in range(K)])
    baseAs, baseBs = float(sA.max()), float(sB.max())
    mixes = np.einsum("mk,kij->mij", subW, Ps, optimize=True)
    preds = mixes.argmax(axis=2)
    baA = ba_batch(yAs, preds[:, As])
    baB = ba_batch(yBs, preds[:, Bs])
    iA, iB = int(np.argmax(baA)), int(np.argmax(baB))
    gA, gB = float(baA[iB]) - baseAs, float(baB[iA]) - baseBs
    multi.append(
        dict(
            seed=sd,
            gain_A=gA,
            gain_B=gB,
            stable=bool(gA > 0 and gB > 0),
            cross_A=float(baA[iB]),
            cross_B=float(baB[iA]),
        )
    )
log("\n== MULTI-SPLIT ROBUSTNESS (same subset, re-fit on 5 stratified splits) ==")
for m in multi:
    log(
        f"  seed={m['seed']:4d} gain_A={m['gain_A']:+.6f} gain_B={m['gain_B']:+.6f} stable={m['stable']}"
    )
n_stable = sum(m["stable"] for m in multi)
log(
    f"stable on {n_stable}/{len(MULTI_SEEDS)} splits -> "
    + ("ROBUST" if n_stable == len(MULTI_SEEDS) else "NOT robust across splits")
)

# ---------------------------------------------------------------- 7. gates & save
gate_A = best["cross_A"] >= TARGET
gate_B = best["cross_B"] >= TARGET
gate_full = max(best["full_avg"], best["full_wA"], best["full_wB"]) >= TARGET
log("\n== TARGET GATES (>= 0.765 on BOTH halves and full 539) ==")
log(
    f"cross_A={best['cross_A']:.6f} -> {gate_A} | cross_B={best['cross_B']:.6f} -> {gate_B} | "
    f"full={max(best['full_avg'], best['full_wA'], best['full_wB']):.6f} -> {gate_full}"
)

blend_probs = np.einsum("k,kij->ij", (wA_ + wB_) / 2.0, Ps).astype(np.float32)
np.save(SAVE_PROBS, blend_probs)
meta = dict(
    script="48_leakfree_meta_ensemble",
    seed=SEED,
    target_ba=TARGET,
    n_holdout=539,
    holdout_prompt_ids=sorted(map(str, hold_prompts)),
    alignment=dict(
        canonical_labels=labels,
        prompt_ids_match_exp33=True,
        y_holdout_matches_exp40_npz=True,
        class_counts=np.bincount(y, minlength=18).tolist(),
    ),
    components=[
        dict(
            name=n,
            provenance=prov,
            ba_full=float(singles_full[i]),
            ba_A=float(singles_A[i]),
            ba_B=float(singles_B[i]),
        )
        for i, (n, _, prov) in enumerate(candidates)
    ],
    missing_artifacts=missing,
    split=dict(n_A=len(A), n_B=len(B), stratified=True, seed=SEED),
    baselines=dict(best_single=names[best_k], full=base_full, A=base_A, B=base_B),
    n_candidates=len(results),
    n_stable_strict=len(stable_strict),
    n_stable_lenient=len(stable_lenient),
    per_half_best_single=dict(
        A=names[strict_kA], A_ba=base_A_strict, B=names[strict_kB], B_ba=base_B_strict
    ),
    selection_criterion=criterion,
    selected=best,
    bootstrap=dict(
        n=N_BOOT,
        seed=SEED,
        delta_mean=float(deltas.mean()),
        delta_ci95=ci.tolist(),
        delta_point=float(ba(y, blend_probs.argmax(1)) - base_full),
        frac_positive=float((deltas > 0).mean()),
    ),
    multi_split=dict(
        seeds=MULTI_SEEDS,
        results=multi,
        n_stable=n_stable,
        robust=bool(n_stable == len(MULTI_SEEDS)),
    ),
    gates=dict(
        cross_A_ge_target=bool(gate_A),
        cross_B_ge_target=bool(gate_B),
        full_ge_target=bool(gate_full),
        all_three=bool(gate_A and gate_B and gate_full),
    ),
    saved_probs=str(SAVE_PROBS.relative_to(ROOT)),
    kaggle_action="NO push / NO submission without explicit KpiX green light.",
)
with open(META, "w") as f:
    json.dump(meta, f, indent=1, default=_json_default)
log(f"\nsaved: {SAVE_PROBS.relative_to(ROOT)} ({blend_probs.shape})")
log(f"saved: {META.relative_to(ROOT)}")
log(
    f"\nverdict: criterion={criterion}; multi-split stable={n_stable}/{len(MULTI_SEEDS)}; "
    f"target 0.765 reached on all three checks = {gate_A and gate_B and gate_full}"
)
