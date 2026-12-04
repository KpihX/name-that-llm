#!/usr/bin/env python3
"""Deployment-matched k=2 evaluation of PB-115 on INFERRED prompt groups.

The canonical gate (``scripts/canonical_gate.py``) scores k=2 subsamples using
the *oracle* ``prompt_id`` groups. The real test CSV has only ``id,text`` and
holds 1-3 passages per prompt, so groups must be inferred from text and the
18-way Hungarian regime is an in-sample artifact. This script replaces ONLY the
evaluation grouping with label-free TF-IDF(word+char)/cosine/average-linkage
clusters, keeping the exact cross-fitted, TS-pinned, Nelder-Mead weights of
``canonical_gate.gate_nm``.

Two PB-115 readouts are compared: the frozen leak-free ``pb115_oof_logits.npy``
(§39) and a prompt-CENTRED refit that subtracts the inferred-group mean of the
115 features before the per-fold LR/LGB head (label-free; no labels in the
centering statistic). The k sweep {100,120,150,180,210} and the fresh seed block
8000-8015 are PRE-DECLARED; nothing is tuned on outer0.

Usage::

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      .venv/bin/python tmp/257_pb115_inferred_groups.py \
        --out assets/outputs/pb115_inferred_groups_meta.json

Examples (API)::

    >>> g = infer_groups(["a b c", "a b d", "z z z"], k=2)
    >>> sum(len(x) for x in g)
    3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler, normalize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tmp"))
import canonical_gate as cg  # noqa: E402


def _load_tmp_module(alias: str, filename: str) -> Any:
    """Import a numbered tmp/ experiment module under a stable alias."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {filename}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pb = _load_tmp_module("pb115_oof_257", "249_pb115_oof.py")
sc = _load_tmp_module("signal_combo_257", "250_signal_combo.py")

OUT = ROOT / "assets" / "outputs"
SPLITS = ROOT / "assets" / "inputs" / "second_split" / "ntl-lora24-fivefold-training" / "lora24"

K_SWEEP = [100, 120, 150, 180, 210]
K_CENTER = 150  # pre-declared: official train has 150 prompts; label-free clustering
FRESH_SEEDS = list(range(8000, 8016))
CANON_SEEDS = list(range(16))
N_OUTER = ("outer0", "outer1", "outer2", "outer3", "outer4")

COMBO_TEMPLATES: dict[str, list[str]] = {
    "base12": [],
    "pb115": ["pb115"],
    "pb115+e2+p2x_g1": ["pb115", "e2", "p2x_g1"],
    "pb115+lo+lg+e2+p2x_g1": ["pb115", "lo", "lg", "e2", "p2x_g1"],
    "pb115+e2+p2x_g1+q8n": ["pb115", "e2", "p2x_g1", "q8n_plain"],
    "pb115+lo+lg+e2+p2x_g1+q8n": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
}


def infer_groups(texts: list[str] | np.ndarray, k: int) -> list[np.ndarray]:
    """Cluster passages with label-free TF-IDF word+char cosine + average linkage.

    Args:
        texts: raw passage strings in train-row order.
        k: requested number of clusters.

    Returns:
        Non-empty lists of global row indices, one per inferred cluster.

    Examples::

        >>> g = infer_groups(["alpha beta", "alpha gamma", "zeta zeta"], 2)
        >>> sorted(len(x) for x in g)
        [1, 2]
    """
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
    X = normalize(X, norm="l2", copy=False)
    sim = (X @ X.T).toarray()
    dist = np.clip(1.0 - sim, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    labels = AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="average"
    ).fit_predict(dist)
    groups = [np.where(labels == i)[0] for i in range(k)]
    return [g for g in groups if len(g) > 0]


def groups_on_rows(groups: list[np.ndarray], rows: np.ndarray) -> list[np.ndarray]:
    """Restrict global groups to an evaluation row subset, keeping size >= 2.

    Args:
        groups: global groups of global train-row indices.
        rows: sorted evaluation rows.

    Returns:
        Groups intersected with ``rows``, each of size at least 2.

    Examples::

        >>> groups_on_rows([np.array([0, 1, 2]), np.array([3])], np.array([0, 1, 3]))
        [array([0, 1])]
    """
    rs = np.array(sorted(rows.tolist()))
    return [g for g in (np.intersect1d(x, rs) for x in groups) if len(g) >= 2]


def score_canonical(
    W: np.ndarray,
    ctx: dict[str, Any],
    groups: list[np.ndarray],
    seeds: list[int],
) -> dict[str, Any]:
    """Per-utkarsh-fold mean k=2 plain-argmax BA (exact ``score_from_w`` shape).

    For oracle groups and seeds 0-15 this reproduces ``canonical_gate.gate_nm``
    bit-for-bit; swapping in inferred groups changes only the subsampling.

    Args:
        W: weighted logits ``(n_signals, N, 18)``.
        ctx: canonical context.
        groups: oracle prompt groups or label-free inferred clusters.
        seeds: RNG seed block.

    Returns:
        Dict with ``mean``, ``per_fold`` and ``n_draws``.

    Examples::

        >>> W = np.zeros((1, ctx['N'], cg.K))
        >>> r = score_canonical(W, ctx, ctx['groups'], [8000])
        >>> r['n_draws']
        5
    """
    detail: dict[int, float] = {}
    all_accs: list[float] = []
    n_sampled = 0
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        logits = np.sum(W[:, te], axis=0)
        gs = groups_on_rows(groups, te)
        loc_of = {int(r): i for i, r in enumerate(te)}
        accs: list[float] = []
        for sd in seeds:
            s = cg.sample(gs, sd)
            loc = np.array([loc_of[int(r)] for r in s])
            accs.append(float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1))))
            n_sampled = len(s)
        detail[f] = float(np.mean(accs))
        all_accs.extend(accs)
    return {
        "mean": float(np.mean(list(detail.values()))),
        "std": float(np.std(all_accs)),
        "n_draws": int(len(seeds) * 5),
        "n_sampled_rows": int(n_sampled),
        "per_fold": detail,
    }


def score_groups(
    W: np.ndarray,
    ctx: dict[str, Any],
    rows: np.ndarray,
    groups: list[np.ndarray],
    seeds: list[int],
) -> dict[str, float]:
    """Mean k=2 plain-argmax balanced accuracy over independent seed draws.

    Args:
        W: weighted logits ``(n_signals, N, 18)`` as built by ``crossfit_weights``.
        ctx: canonical context (holds integer labels ``y``).
        rows: global train-row indices to score.
        groups: group set to subsample (oracle prompt_id or inferred clusters).
        seeds: RNG seed block; 8000+ is the untouched evaluation block.

    Returns:
        Dict with ``mean``, ``std`` and ``n_draws``.

    Examples::

        >>> W = np.zeros((1, ctx['N'], cg.K))
        >>> r = score_groups(W, ctx, np.arange(40), groups_on_rows(
        ...     [np.arange(20), np.arange(20, 40)], np.arange(40)), [8000])
        >>> r['n_draws']
        1
    """
    te = np.sort(rows)
    logits = np.sum(W[:, te], axis=0)
    gs = groups_on_rows(groups, te)
    if not gs:
        raise RuntimeError("no group with >=2 rows in evaluation subset")
    loc_of = {int(r): i for i, r in enumerate(te)}
    accs: list[float] = []
    for sd in seeds:
        s = cg.sample(gs, sd)
        loc = np.array([loc_of[int(r)] for r in s])
        accs.append(float(balanced_accuracy_score(ctx["y"][s], logits[loc].argmax(1))))
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "n_draws": int(len(accs)),
        "n_sampled_rows": int(len(cg.sample(gs, seeds[0]))),
    }


def crossfit_weights(
    Z: dict[str, np.ndarray],
    ctx: dict[str, Any],
    fit_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Reproduce ``canonical_gate.gate_nm`` weight fitting, optionally masked.

    With ``fit_rows=None`` this is bit-identical to the fitting half of
    ``gate_nm`` (TS pinned 0.45, 4 Nelder-Mead restarts, 70 iters). With an
    explicit row set the weights are fitted without the excluded rows' labels,
    enabling prompt-disjoint outer-fold scoring.

    Args:
        Z: dict of z-scored ``(N, 18)`` signals in CLASSES column order.
        ctx: canonical context.
        fit_rows: rows whose labels may be used for weight fitting.

    Returns:
        ``(n_signals, N, 18)`` weighted-logit array.

    Examples::

        >>> W = crossfit_weights(cg.base_z(), cg.context())
        >>> W.shape
        (12, 2699, 18)
    """
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in cg.FIX.items() if k in names}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    psum = sum(fixed_idx.values())
    y, folds = ctx["y"], ctx["folds"]
    avail = np.arange(ctx["N"]) if fit_rows is None else np.sort(fit_rows)
    W = np.zeros((len(names), ctx["N"], cg.K))
    for f in range(5):
        # In-fold: exact gate_nm split (fit on other 4 folds, fill this fold).
        # Outer: fit rows exclude the evaluated outer fold; fill only its rows.
        if fit_rows is None:
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
        else:
            tr = np.intersect1d(np.where(folds != f)[0], avail)
            te = np.setdiff1d(np.where(folds == f)[0], avail)
        if len(tr) == 0 or len(te) == 0:
            continue
        xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v: np.ndarray, tr: np.ndarray = tr, xtr: np.ndarray = xtr) -> float:
            w = cg.build_w(names, v, fixed_idx, psum)
            return -balanced_accuracy_score(y[tr], np.tensordot(w, xtr, axes=1).argmax(1))

        best, best_val = None, -1.0
        for seed in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > best_val:
                best_val, best = -rr.fun, cg.build_w(names, rr.x, fixed_idx, psum)
        if best is None:
            raise RuntimeError("Nelder-Mead produced no usable weights")
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return W


def build_centered_pb115(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, center_groups: list[np.ndarray]
) -> np.ndarray:
    """Refit the PB-115 head on group-centred features (label-free centring).

    The group means are computed from the 115 features only (no labels), once,
    on all 2699 rows with the pre-declared ``K_CENTER=150`` inferred clusters.
    Each fold then fits StandardScaler / LR / 3x LGB on the fit rows only.

    Args:
        X: raw ``(2699, 115)`` PB-115 features in train-row order.
        y: integer labels.
        folds: prompt-disjoint utkarsh fold ids.
        center_groups: label-free groups whose feature means are subtracted.

    Returns:
        ``(2699, 18)`` log-probability matrix.

    Examples::

        >>> L = build_centered_pb115(X[:20], y[:20], folds[:20], [np.arange(20)])
        >>> L.shape
        (20, 18)
    """
    Xc = np.asarray(X, dtype=float).copy()
    for g in center_groups:
        Xc[g] -= X[g].mean(0)
    proba = np.zeros((len(y), cg.K), dtype=float)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        sc = StandardScaler().fit(Xc[tr])
        lr = LogisticRegression(C=0.025, class_weight="balanced", max_iter=2000)
        lr.fit(sc.transform(Xc[tr]), y[tr])
        p_lr = lr.predict_proba(sc.transform(Xc[te]))
        lgb_probs = []
        for seed in (42, 1042, 2042):
            model = LGBMClassifier(
                objective="multiclass",
                num_class=18,
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=seed,
                verbose=-1,
                n_jobs=2,
            )
            model.fit(Xc[tr], y[tr])
            lgb_probs.append(model.predict_proba(Xc[te]))
        p = 0.55 * p_lr + 0.45 * np.mean(lgb_probs, axis=0)
        proba[te] = np.clip(p, 1e-10, 1)
        print(
            f"  centered fold{f} n={len(te)} argmax_BA="
            f"{balanced_accuracy_score(y[te], p.argmax(1)):.6f}",
            flush=True,
        )
    return np.log(proba)


def outer_rows(ctx: dict[str, Any], name: str) -> np.ndarray:
    """Train-row indices of one prompt-disjoint outer fold."""
    ids = np.load(SPLITS / name / "validation_features.npz", allow_pickle=True)["ids"].tolist()
    return np.array([ctx["id2row"][str(i)] for i in ids], dtype=int)


def _atomic_write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Run the full pre-declared inferred-group PB-115 evaluation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT / "pb115_inferred_groups_meta.json")
    parser.add_argument(
        "--centered-out", type=Path, default=OUT / "pb115_centered_k150_oof_logits.npy"
    )
    args = parser.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = sc.load_candidates()

    print("clustering text (label-free TF-IDF word+char / cosine / average linkage)", flush=True)
    texts = ctx["train"]["text"].astype(str).tolist()
    inferred = {k: infer_groups(texts, k) for k in K_SWEEP}
    cluster_meta = {}
    for k, g in inferred.items():
        sizes = np.array([len(x) for x in g])
        cluster_meta[str(k)] = {
            "n_clusters": int(len(g)),
            "min_size": int(sizes.min()),
            "max_size": int(sizes.max()),
            "mean_size": float(sizes.mean()),
            "n_singletons": int((sizes == 1).sum()),
        }
        print(f"  k={k}: sizes {sizes.min()}..{sizes.max()} mean {sizes.mean():.1f}", flush=True)

    # Centered PB-115 readout (label-free centring with k=150 inferred groups).
    print("building centered PB-115 OOF (label-free, k=150)", flush=True)
    Xraw = pb.load_features()
    Lcenter = build_centered_pb115(Xraw, ctx["y"], ctx["folds"], inferred[K_CENTER])
    args.centered_out.parent.mkdir(parents=True, exist_ok=True)
    tmpnpy = args.centered_out.with_name(f"{args.centered_out.stem}.atomic.npy")
    with tmpnpy.open("wb") as fh:
        np.save(fh, Lcenter)
    tmpnpy.replace(args.centered_out)
    cands["pb115_center"] = cg.normz(Lcenter)

    base_guard = cg.baseline(ctx)
    guard_center = cg.guarded_accept(Lcenter, "pb115_center_k150", ctx, base_guard)
    print("guard centered:", json.dumps(guard_center), flush=True)
    _atomic_write(OUT / "canonical_gate_pb115_center_k150.json", guard_center)

    report: dict[str, Any] = {
        "protocol": "k2_plain_argmax_inferred_groups_fresh_seeds_8000_8016",
        "note": "Evaluation grouping only is changed; cross-fitted TS-pinned NM "
        "weights are exactly canonical_gate.gate_nm. No tuning on outer0.",
        "baseline_ref": cg.REF,
        "k_sweep": K_SWEEP,
        "k_center": K_CENTER,
        "seeds_fresh": [FRESH_SEEDS[0], FRESH_SEEDS[-1]],
        "seeds_canonical": [CANON_SEEDS[0], CANON_SEEDS[-1]],
        "clusters": cluster_meta,
        "guard_pb115_center": guard_center,
        "combos": {},
        "outer_transfer": {},
        "reproduction": {},
    }

    Wcache: dict[tuple[str, str, str], np.ndarray] = {}

    def get_W(label: str, variant: str, outer: str | None) -> np.ndarray:
        key = (label, variant, outer or "infold")
        if key not in Wcache:
            Z = dict(base)
            for nm in COMBO_TEMPLATES[label]:
                nm_eff = "pb115_center" if (variant == "center" and nm == "pb115") else nm
                Z[nm_eff] = cands[nm_eff]
            fit_rows = (
                None if outer is None else np.setdiff1d(np.arange(ctx["N"]), outer_rows(ctx, outer))
            )
            Wcache[key] = crossfit_weights(Z, ctx, fit_rows)
        return Wcache[key]

    for variant in ("plain", "center"):
        for label, names in COMBO_TEMPLATES.items():
            W = get_W(label, variant, None)
            entry: dict[str, Any] = {"signals": names}
            if variant == "center":
                entry["signals"] = ["pb115_center" if x == "pb115" else x for x in names]
            canon = score_canonical(W, ctx, ctx["groups"], CANON_SEEDS)
            entry["oracle_canon_seeds_0_15"] = canon
            entry["oracle_fresh"] = score_canonical(W, ctx, ctx["groups"], FRESH_SEEDS)
            entry["inferred_fresh"] = {}
            for k in K_SWEEP:
                r = score_canonical(W, ctx, inferred[k], FRESH_SEEDS)
                entry["inferred_fresh"][str(k)] = r
                print(
                    f"{variant:5s} {label:28s} oracle={r['mean']:.6f} "
                    f"(canon {canon['mean']:.6f}) inferred k={k} {r['mean']:.6f}",
                    flush=True,
                )
            # Reproduction of canonical_gate.gate_nm for the plain variant.
            if variant == "plain":
                Z = dict(base)
                for nm in names:
                    Z[nm] = cands[nm]
                gate, _ = cg.gate_nm(Z, ctx)
                entry["canonical_gate_nm"] = gate
                entry["repro_abs_diff"] = abs(gate - canon["mean"])
                report["reproduction"][f"{label}"] = {
                    "inferred_oracle_canon": canon["mean"],
                    "canonical_gate_nm": gate,
                    "abs_diff": abs(gate - canon["mean"]),
                }
            report["combos"][f"{label}|{variant}"] = entry
            _atomic_write(args.out, report)

    # Prompt-disjoint outer transfer, oracle vs inferred (all pre-declared k).
    for variant in ("plain", "center"):
        for label in COMBO_TEMPLATES:
            folds_report: dict[str, Any] = {}
            for outer in ("outer1", "outer2", "outer3", "outer4"):
                rows = outer_rows(ctx, outer)
                W = get_W(label, variant, outer)
                folds_report[outer] = {
                    "n_rows": int(len(rows)),
                    "oracle_fresh": score_groups(W, ctx, rows, ctx["groups"], FRESH_SEEDS),
                    "inferred_fresh": {
                        str(k): score_groups(W, ctx, rows, inferred[k], FRESH_SEEDS)
                        for k in K_SWEEP
                    },
                }
            summary = {}
            for k in ["oracle"] + [str(x) for x in K_SWEEP]:
                vals = [
                    (v["oracle_fresh"] if k == "oracle" else v["inferred_fresh"][k])["mean"]
                    for v in folds_report.values()
                ]
                summary[k] = {
                    "mean": float(np.mean(vals)),
                    "min": float(np.min(vals)),
                    "n_ge_0765": int(sum(v >= 0.765 for v in vals)),
                }
            report["outer_transfer"][f"{label}|{variant}"] = {
                "folds": folds_report,
                "summary": summary,
            }
            print(
                f"outer {variant:5s} {label:28s} "
                f"oracle mean={summary['oracle']['mean']:.6f} "
                f"inferred k150 mean={summary['150']['mean']:.6f}",
                flush=True,
            )
            _atomic_write(args.out, report)

    report["elapsed_s"] = float(time.time() - t0)
    _atomic_write(args.out, report)
    print(f"saved {args.out} in {report['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
