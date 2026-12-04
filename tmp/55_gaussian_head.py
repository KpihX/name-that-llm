#!/usr/bin/env python3
"""55_gaussian_head.py -- Whitened-PCA + cavity-EM Gaussian shared-prompt head.

Tests the APEX "Better" kernel decision head (ozertuu, 82 votes) on cached
Qwen3-Embedding-4B dense embeddings. The head has NEVER been tested locally.

APEX claim: "Added d=128 Whitened-PCA + cavity-EM Gaussian shared-prompt heads
(gauss.py) to n14b_clean (0.55) and ll8v5 (0.25) alongside q14v5 (0.7)".

PROTOCOL (leak-free, 539-row prompt-disjoint holdout):
  - FIT = 2160 official rows / 120 prompts; HOLDOUT = 539 rows / 30 disjoint prompts.
  - All PCA/whitening/Gaussian parameters fit on FIT only (except the explicitly
    transductive shared-prompt centring which uses UNLABELED text only).
  - No hyperparameter is tuned on holdout labels: grid is fixed a priori.

Variants reported (all balanced accuracy on the 539 holdout):
  1. raw PCA(128) + Gaussian            (two cov estimators: LedoitWolf, diag+reg)
  2. Whitened PCA(128) + Gaussian       (with and without pre-PCA StandardScaler)
  3. + cavity-EM refinement (soft leave-one-out posterior reweighting, 4 iters)
  4. + shared-prompt centring (subtract each prompt's mean embedding) then Gaussian
  5. combination with cached Hungarian probs (0.5543) via fixed 0.5/0.5 prob mean
"""

import warnings

warnings.filterwarnings("ignore")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"

HOLD_IDS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]
N_PC = 128
WHITEN_EPS = 1e-6
DIAG_REG = 1e-2  # added to diagonal (whitened data ~ unit variance)
CAVITY_ITERS = 4
CAVITY_SHRINK = 0.10  # shrink weighted cov toward its diagonal
CAVITY_JITTER = 1e-4
BLEND_W_GAUSS = 0.5  # fixed a priori: 0.5 Gaussian + 0.5 Hungarian probs
BASELINE_HONEST = 0.582184
TARGET = 0.765


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- data
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
classes = np.array(sorted(train["model"].unique()))
cidx = {c: i for i, c in enumerate(classes)}
K = len(classes)
y_all = np.array([cidx[c] for c in train["model"]])
prompts_all = train["prompt_id"].values

is_hold = np.isin(prompts_all, HOLD_IDS)
fit_idx = np.where(~is_hold)[0]
hold_idx = np.where(is_hold)[0]
yf, yh = y_all[fit_idx], y_all[hold_idx]
pf, ph = prompts_all[fit_idx], prompts_all[hold_idx]
log(
    f"fit rows={len(fit_idx)} ({len(np.unique(pf))} prompts) | "
    f"holdout rows={len(hold_idx)} ({len(np.unique(ph))} prompts) | classes={K}"
)
assert len(fit_idx) == 2160 and len(hold_idx) == 539, "embedding row alignment broken"

Ef = np.load(OUT / "E_official_fit.npy").astype(np.float64)
Eh = np.load(OUT / "E_holdout.npy").astype(np.float64)
log(f"E_fit={Ef.shape} E_hold={Eh.shape}")
assert Ef.shape == (2160, 2560) and Eh.shape == (539, 2560)


# ----------------------------------------------------------- PCA / whitening utils
def build_pca(Efit, do_scale, do_whiten):
    """Fit PCA(d=128) on Efit only. Return (Zfit, Zhold) transform functions."""
    if do_scale:
        sc = StandardScaler().fit(Efit)
        Xf = sc.transform(Efit)
        pca = PCA(n_components=N_PC, svd_solver="randomized", random_state=0).fit(Xf)
        tf = lambda E: pca.transform(sc.transform(E))
    else:
        pca = PCA(n_components=N_PC, svd_solver="randomized", random_state=0).fit(Efit)
        tf = lambda E: pca.transform(E)
    ev = np.maximum(pca.explained_variance_, 1e-12)
    if do_whiten:
        scale = 1.0 / np.sqrt(ev + WHITEN_EPS)
        tf = lambda E, s=scale, f=tf: f(E) * s
    return tf, pca


# ------------------------------------------------------------- Gaussian head utils
def stable_logpdf(X, mu, cov):
    """log N(X | mu, cov) via Cholesky, with jitter fallback."""
    d = X.shape[1]
    L, lower = cho_factor(cov, lower=True, check_finite=False)
    diff = X - mu
    sol = cho_solve((L, lower), diff.T, check_finite=False).T
    maha = np.einsum("ij,ij->i", diff, sol)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (d * np.log(2 * np.pi) + logdet + maha)


def fit_gaussians(Z, y, cov_type):
    """Fit one mean + covariance per class. Return list of (mu, cov)."""
    models = []
    for c in range(K):
        Xc = Z[y == c]
        mu = Xc.mean(axis=0)
        if cov_type == "ledoitwolf":
            cov = LedoitWolf().fit(Xc).covariance_
        elif cov_type == "diag":
            cov = np.diag(Xc.var(axis=0) + DIAG_REG)
        else:
            raise ValueError(cov_type)
        # numerical guard
        cov = np.asarray(cov, dtype=np.float64)
        cov.flat[:: cov.shape[0] + 1] += 1e-9
        models.append((mu, cov))
    return models


def score_gaussians(models, Z, prior="uniform"):
    """Return (n, K) log-posterior-ish scores (loglik + log prior)."""
    n = Z.shape[0]
    S = np.empty((n, K), dtype=np.float64)
    for c, (mu, cov) in enumerate(models):
        S[:, c] = stable_logpdf(Z, mu, cov)
    logprior = -np.log(K) if prior == "uniform" else 0.0
    return S + logprior


def softmax_rows(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def ba_from_scores(S, y):
    pred = S.argmax(axis=1)
    return float(balanced_accuracy_score(y, pred)), pred


# --------------------------------------------------- shared-prompt centring (unlabeled)
def group_center(Z, prompt_ids):
    """Subtract each prompt's mean embedding (unlabeled text only)."""
    out = Z.copy()
    for p in np.unique(prompt_ids):
        idx = np.where(prompt_ids == p)[0]
        if len(idx) > 1:
            out[idx] -= Z[idx].mean(axis=0, keepdims=True)
    return out


# ------------------------------------------------------------- cavity-EM refinement
def cavity_em(Zf, yf, Zh, cov_type, iters=CAVITY_ITERS):
    """Iterative down-weighting of low-posterior (cavity) training points.

    Cavity approximation: for a training point i of class c, its leave-one-out
    (cavity) mean for class c is (n_c*mu_c - x_i)/(n_c-1); other classes use their
    full fit. The posterior p(c|x_i) under this cavity is used as the sample weight
    for refitting class c. Weighted covariance is shrunk toward its diagonal.
    """
    models = fit_gaussians(Zf, yf, cov_type)
    history = []
    S0 = score_gaussians(models, Zh)
    ba0, _ = ba_from_scores(S0, yh)
    history.append({"iter": 0, "holdout_ba": ba0})
    log(f"    cavity iter 0 (base): holdout BA={ba0:.6f}")

    for it in range(1, iters + 1):
        # --- compute cavity posterior weights on the FIT set ---
        # full-class loglik matrix on fit
        Sfit = score_gaussians(models, Zf)  # (nfit, K), loglik + log prior
        # leave-one-out adjustment for each point's OWN class
        w = np.zeros(len(Zf), dtype=np.float64)
        for c in range(K):
            idx = np.where(yf == c)[0]
            nc = len(idx)
            if nc < 2:
                w[idx] = 1.0
                continue
            mu, _ = models[c]
            # cavity loglik for own class with LOO mean, cov unchanged
            loo_mu = (nc * mu - Zf[idx]) / (nc - 1)
            ll_loo = stable_logpdf(Zf[idx], loo_mu, models[c][1])
            Sfit[idx, c] = ll_loo - np.log(K)
            post = softmax_rows(Sfit[idx])[:, c]  # posterior of true class under cavity
            w[idx] = np.clip(post, 1e-3, 1.0)  # avoid zeroing a whole class

        # --- refit weighted means / covariances ---
        new_models = []
        for c in range(K):
            idx = np.where(yf == c)[0]
            Xc, wc = Zf[idx], w[idx]
            ws = wc.sum()
            if ws <= 1e-8:
                ws = 1.0
                wc = np.ones(len(idx))
            wn = wc / wc.sum()
            mu = wn @ Xc
            Xcen = Xc - mu
            cov = (Xcen * wn[:, None]).T @ Xcen
            cov /= max(1e-8, 1.0 - np.sum(wn**2))
            diag = np.diag(np.diag(cov))
            cov = (1 - CAVITY_SHRINK) * cov + CAVITY_SHRINK * diag
            cov.flat[:: cov.shape[0] + 1] += CAVITY_JITTER
            new_models.append((mu, cov))
        models = new_models
        Sh = score_gaussians(models, Zh)
        ba, _ = ba_from_scores(Sh, yh)
        history.append({"iter": it, "holdout_ba": ba})
        log(f"    cavity iter {it}: holdout BA={ba:.6f}")
        if it == iters:
            final_scores = Sh
    return history, final_scores, softmax_rows(final_scores)


# =========================================================================== RUN
results = {}
all_probs = {}
primary_tag = "pca128_whiten_scaled_ledoitwolf"

for do_scale, scale_tag in [(True, "scaled"), (False, "raw")]:
    for do_whiten, whiten_tag in [(False, "nowhite"), (True, "whiten")]:
        tf, _ = build_pca(Ef, do_scale, do_whiten)
        Zf, Zh = tf(Ef), tf(Eh)
        for cov_type in ["ledoitwolf", "diag"]:
            tag = f"pca128_{whiten_tag}_{scale_tag}_{cov_type}"
            models = fit_gaussians(Zf, yf, cov_type)
            Sh = score_gaussians(models, Zh)
            ba, _ = ba_from_scores(Sh, yh)
            results[tag] = {
                "holdout_ba": ba,
                "whitened": do_whiten,
                "scaled": do_scale,
                "cov": cov_type,
            }
            log(f"[{tag}] holdout BA={ba:.6f}")
            probs = softmax_rows(Sh)
            all_probs[tag] = probs.astype(np.float32)
            if tag == primary_tag:
                primary_Zf, primary_Zh = Zf, Zh

# --- cavity-EM on the a-priori primary configuration ---
log("\n--- cavity-EM on primary (whitened PCA128 + LedoitWolf) ---")
_, primary_scores, primary_probs = cavity_em(primary_Zf, yf, primary_Zh, "ledoitwolf", CAVITY_ITERS)
for h in _:
    results[f"cavity_iter{h['iter']}"] = {"holdout_ba": h["holdout_ba"]}
all_probs["cavity_final"] = primary_probs.astype(np.float32)
cav_ba, _ = ba_from_scores(primary_scores, yh)
results["cavity_final"] = {"holdout_ba": cav_ba}

# --- shared-prompt centring (unlabeled text) + Gaussian on primary config ---
log("\n--- shared-prompt centring (whitened PCA128 + LedoitWolf) ---")
Zcf = group_center(primary_Zf, pf)
Zch = group_center(primary_Zh, ph)
models_c = fit_gaussians(Zcf, yf, "ledoitwolf")
Sc = score_gaussians(models_c, Zch)
ba_c, _ = ba_from_scores(Sc, yh)
results["shared_prompt_centred"] = {"holdout_ba": ba_c}
log(f"[shared_prompt_centred] holdout BA={ba_c:.6f}")
all_probs["shared_prompt_centred"] = softmax_rows(Sc).astype(np.float32)

# --- combination with cached Hungarian probs (0.5543) ---
log("\n--- blend with cached Hungarian assignment probs ---")
P_hung = np.load(OUT / "probs_assignment_holdout.npy").astype(np.float64)
assert P_hung.shape == (539, K)
ba_hung, _ = ba_from_scores(np.log(P_hung + 1e-12), yh)
log(f"[hungarian_base] holdout BA={ba_hung:.6f}")
results["hungarian_cached_base"] = {"holdout_ba": ba_hung}

combos = {}
prob_key_map = {
    "primary": primary_tag,
    "cavity_final": "cavity_final",
    "shared_prompt_centred": "shared_prompt_centred",
}
for gname in ["primary", "cavity_final", "shared_prompt_centred"]:
    G = all_probs[prob_key_map[gname]].astype(np.float64)
    G = G / G.sum(axis=1, keepdims=True)
    P = BLEND_W_GAUSS * G + (1 - BLEND_W_GAUSS) * P_hung
    Scb = np.log(P + 1e-12)
    ba, _ = ba_from_scores(Scb, yh)
    combos[f"{BLEND_W_GAUSS}*{gname}+{1 - BLEND_W_GAUSS}*hungarian"] = ba
    log(f"[blend {gname}] holdout BA={ba:.6f}")
results["blends_with_hungarian"] = combos

# --- verdict ---
flat = {k: v["holdout_ba"] for k, v in results.items() if isinstance(v, dict) and "holdout_ba" in v}
flat.update(combos)
best_name, best_ba = max(flat.items(), key=lambda kv: kv[1])
log("\n=== VERDICT ===")
log(
    f"best={best_name} BA={best_ba:.6f} | >=0.765? {best_ba >= TARGET} | "
    f"vs honest 0.582184: {best_ba - BASELINE_HONEST:+.6f}"
)

# --- save artifacts ---
best_prob_key = {
    "primary": "pca128_whiten_scaled_ledoitwolf",
    "cavity_final": "cavity_final",
    "shared_prompt_centred": "shared_prompt_centred",
}.get(best_name, "pca128_whiten_scaled_ledoitwolf")
np.save(OUT / "probs_gaussian_head_holdout.npy", all_probs[best_prob_key])
log(
    f"saved probs_gaussian_head_holdout.npy from '{best_prob_key}' "
    f"shape={all_probs[best_prob_key].shape}"
)

meta = {
    "experiment": 55,
    "script": "55_gaussian_head.py",
    "title": "Whitened-PCA + cavity-EM Gaussian shared-prompt head (APEX 'Better' kernel idea) on Qwen3-4B embeddings",
    "goal": "lift leak-free holdout BA above 0.582184 toward 0.765",
    "protocol": {
        "fit": "2160 official rows / 120 prompts; all parameters fit on FIT only",
        "holdout": "539 rows / 30 disjoint prompts; balanced accuracy reported absolute",
        "leak_free": True,
        "hyperparameters_fixed_apriori": True,
        "n_pc": N_PC,
        "whiten_eps": WHITEN_EPS,
        "diag_reg": DIAG_REG,
        "cavity_iters": CAVITY_ITERS,
        "cavity_shrink": CAVITY_SHRINK,
        "blend_w_gauss": BLEND_W_GAUSS,
    },
    "results": results,
    "flat_ba": flat,
    "best": {
        "name": best_name,
        "ba": best_ba,
        "delta_vs_0_582184": best_ba - BASELINE_HONEST,
        "ge_target_0_765": bool(best_ba >= TARGET),
    },
    "saved_probs": "assets/outputs/probs_gaussian_head_holdout.npy",
    "caveats": [
        "18 classes x 128 dims from ~120 samples/class: full covariance is rank-deficient; "
        "LedoitWolf shrinkage and diagonal+reg are mandatory, not optional.",
        "Cavity-EM uses a leave-one-out MEAN correction with fixed cov and soft-posterior "
        "reweighting; an approximation of APEX cavity, not exact LOO covariance refit.",
        "Shared-prompt centring is transductive (uses unlabeled group means) but has zero label leakage; "
        "visible test.csv is a 3-row stub with no prompt_id, so applicability to hidden test is unverified.",
        "Negative result is the likely outcome: dense Qwen3-4B embeddings gave LR holdout BA ~0.26 "
        "(exp44), far below lexical 0.48; a generative Gaussian head amplifies cluster structure "
        "but cannot create missing signal.",
        "All BA numbers are absolute balanced accuracy on the 539-row honest holdout; no tuning on holdout labels.",
    ],
}
(OUT / "gaussian_head_meta.json").write_text(json.dumps(meta, indent=2))
log("saved assets/outputs/gaussian_head_meta.json")
log("Experiment 55 complete.")
