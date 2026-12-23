#!/usr/bin/env python3
"""Piste G gate, split execution (2026-12-22 20:00 checkin): ridge OOF per arm
computed on the arm's own X host (features local, transfer via VM too slow).
ridge_oof/centred copied VERBATIM from gate_frozen.py (sha 8fb77cb1...);
blend evaluation unchanged in gate_frozen_eval.py. Args: arm.
Layout in cwd (fam21-<arm> root): train.csv folds.npy out22/<arm>_frozen_features.npy
Writes out22/frozen_<arm>_{concat,layer5,centred}_oof.npy (float32, as gate)."""
import csv, sys
import numpy as np

CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
arm = sys.argv[1]
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows])
prompts = [r["prompt_id"] for r in rows]
folds = np.load("folds.npy"); assert folds.shape == (2699,) and len(rows) == 2699
ALPHA = 30.0

def ridge_oof(X):
    """Fold-held ridge (dual form), class-balanced sample weights."""
    oof = np.zeros((2699, 18))
    Y = np.eye(18)[y]
    for f in range(5):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        cnt = np.bincount(y[tr], minlength=18).astype(np.float64)
        w = 1.0 / cnt[y[tr]]; w *= len(w) / w.sum()
        sw = np.sqrt(w)
        A = Xtr * sw[:, None]; B = Y[tr] * sw[:, None]
        K = A @ A.T
        coef = np.linalg.solve(K + ALPHA * np.eye(len(A)), B)
        oof[te] = (Xte @ A.T) @ coef
    assert np.isfinite(oof).all()
    return oof

def centred(X):
    Xc = X.copy(); groups = {}
    for i, p in enumerate(prompts): groups.setdefault(p, []).append(i)
    for idx in groups.values():
        Xc[idx] = X[idx] - X[idx].mean(0)
    return Xc

F = np.load(f"out22/{arm}_frozen_features.npy").astype(np.float32)
assert F.shape[0] == 2699 and F.ndim == 3, (arm, F.shape)
X = F.reshape(2699, -1)
for name, sig in [(f"{arm}_concat", ridge_oof(X)),
                  (f"{arm}_layer5", ridge_oof(F[:, 5, :])),
                  (f"{arm}_centred", ridge_oof(centred(X)))]:
    np.save(f"out22/frozen_{name}_oof.npy", sig.astype(np.float32))
    pred = sig.argmax(1)
    ba = float(np.mean([(pred[y == c] == c).mean() for c in range(18)]))
    print(name, "BA", round(ba, 4), flush=True)
print("RIDGE_ARM_DONE", arm)
