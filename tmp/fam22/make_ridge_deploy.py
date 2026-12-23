#!/usr/bin/env python3
"""Granite frozen ridge deploy weights (2026-12-22, gate piste G PASS).
Per-fold primal weights from the exact gate ridge (alpha=30, class-balanced,
per-fold standardisation): W_f = A^T coef, prediction ((x-mu)/sd) @ W_f.
Verifies OOF reproduction vs out22/frozen_granite_concat_oof.npy.
Run on carrelet in /tmp/ntl/fam21-granite (features local, CPU).
Writes out22/granite_ridge_deploy.npz {W (5,D,18) f32, mu (5,D) f32, sd (5,D) f32}."""
import csv
import numpy as np
CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows])
folds = np.load("folds.npy"); assert folds.shape == (2699,)
F = np.load("out22/granite_frozen_features.npy").astype(np.float32)
X = F.reshape(2699, -1); D = X.shape[1]
ALPHA = 30.0
W = np.zeros((5, D, 18), dtype=np.float32)
MU = np.zeros((5, D), dtype=np.float32); SD = np.zeros((5, D), dtype=np.float32)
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
    coef = np.linalg.solve(A @ A.T + ALPHA * np.eye(len(A)), B)
    Wf = A.T @ coef
    W[f], MU[f], SD[f] = Wf.astype(np.float32), mu, sd
    oof[te] = Xte @ Wf
    print("fold", f, "done", flush=True)
ref = np.load("out22/frozen_granite_concat_oof.npy").astype(np.float64)
print("OOF max diff vs gate", float(np.abs(oof - ref).max()),
      "argmax agree", float((oof.argmax(1) == ref.argmax(1)).mean()))
assert np.abs(oof - ref).max() < 1e-4
# deploy-path check: float32 weights, mean of 5 fold normz (worker recipe)
def normz(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
ens = np.mean([normz(((X - MU[f]) / SD[f]) @ W[f]) for f in range(5)], axis=0)
print("5fold-ens on train (in-sample folds, sanity only) BA",
      float(np.mean([(ens.argmax(1)[y == c] == c).mean() for c in range(18)])))
np.savez_compressed("out22/granite_ridge_deploy.npz", W=W, mu=MU, sd=SD)
print("saved out22/granite_ridge_deploy.npz", W.shape)
