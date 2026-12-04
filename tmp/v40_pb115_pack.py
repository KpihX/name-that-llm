"""Compact, loss-minimal serialization of the three fitted PB-115 LGB boosters.

A LightGBM 220-round / 18-class text model is ~6.7 MB (gz ~2.7 MB), so three of
them cannot fit the notebook's <=3 MB head budget.  This module stores only the
prediction-relevant arrays (14 internal nodes + 15 leaves per tree, float32
thresholds/leaf values, int8 children, uint8 features) and reimplements the
tree walk in numpy.  It reproduces LightGBM's multiclass probabilities to ~1e-6.
"""

from __future__ import annotations

import io

import numpy as np

N_INTERNAL = 14  # num_leaves 15 -> 14 split nodes per tree
N_LEAVES = 15
N_TREES = 220 * 18


def _walk(node, feat, thr, left, right, dtype, dleft, leaf, ni, nl):
    if "left_child" in node:
        i = ni[0]
        ni[0] += 1
        feat[i] = int(node["split_feature"])
        thr[i] = float(node["threshold"])
        dtype[i] = 1 if str(node["decision_type"]).strip() == "==" else 0
        dleft[i] = 1 if bool(node["default_left"]) else 0
        left[i] = _walk(node["left_child"], feat, thr, left, right, dtype, dleft, leaf, ni, nl)
        right[i] = _walk(node["right_child"], feat, thr, left, right, dtype, dleft, leaf, ni, nl)
        return i
    j = N_INTERNAL + nl[0]
    nl[0] += 1
    leaf[j] = float(node["leaf_value"])
    return j


def pack_boosters(boosters) -> dict[str, np.ndarray]:
    """Return compact arrays stacked as (n_seed, n_tree, n_node)."""
    feat = np.zeros((len(boosters), N_TREES, N_INTERNAL), dtype=np.uint8)
    thr = np.zeros((len(boosters), N_TREES, N_INTERNAL), dtype=np.float32)
    left = np.zeros((len(boosters), N_TREES, N_INTERNAL), dtype=np.int8)
    right = np.zeros((len(boosters), N_TREES, N_INTERNAL), dtype=np.int8)
    dtype = np.zeros((len(boosters), N_TREES, N_INTERNAL), dtype=np.uint8)
    dleft = np.zeros((len(boosters), N_TREES, N_INTERNAL), dtype=np.uint8)
    leaf = np.zeros((len(boosters), N_TREES, N_INTERNAL + N_LEAVES), dtype=np.float32)
    for s, booster in enumerate(boosters):
        trees = booster.dump_model()["tree_info"]
        assert len(trees) == N_TREES, len(trees)
        for t, info in enumerate(trees):
            ni, nl = [0], [0]
            _walk(
                info["tree_structure"],
                feat[s, t],
                thr[s, t],
                left[s, t],
                right[s, t],
                dtype[s, t],
                dleft[s, t],
                leaf[s, t],
                ni,
                nl,
            )
            assert ni[0] == N_INTERNAL and nl[0] == N_LEAVES
    return dict(feat=feat, thr=thr, left=left, right=right, dtype=dtype, dleft=dleft, leaf=leaf)


def to_bytes(pack: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **pack)
    return buf.getvalue()


def from_bytes(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def predict_pack(pack: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Multiclass probabilities in LightGBM class order (softmax of tree sums)."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    feat, thr = pack["feat"], pack["thr"]
    left, right = pack["left"], pack["right"]
    dtype, dleft, leaf = pack["dtype"], pack["dleft"], pack["leaf"]
    ns, nt = feat.shape[:2]
    probs = np.zeros((n, 18), dtype=np.float64)
    cls = np.arange(nt) % 18
    for s in range(ns):
        score = np.zeros((n, 18), dtype=np.float64)
        F, T = feat[s], thr[s]
        L, R = left[s], right[s]
        DT, DL, LV = dtype[s], dleft[s], leaf[s]
        node = np.zeros((n, nt), dtype=np.int16)
        for _ in range(N_INTERNAL):
            active = node < N_INTERNAL
            if not active.any():
                break
            rows, trees = np.nonzero(active)
            k = node[rows, trees]
            f = F[trees, k].astype(np.intp)
            v = X[rows, f]
            t = T[trees, k].astype(np.float64)
            eq = DT[trees, k] == 1
            go_left = np.where(np.isnan(v), DL[trees, k] == 1, np.where(eq, v == t, v <= t))
            node[rows, trees] = np.where(go_left, L[trees, k], R[trees, k])
        vals = LV[np.arange(nt)[None, :], node]
        for c in range(18):
            score[:, c] += vals[:, cls == c].sum(1)
        z = score - score.max(1, keepdims=True)
        e = np.exp(z)
        probs += e / e.sum(1, keepdims=True)
    return probs / ns
