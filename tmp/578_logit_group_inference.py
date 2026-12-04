#!/usr/bin/env python3
"""Compare prompt-group inference by OOF-logit clustering vs TF-IDF (research).

The deployed test set has no ``prompt_id``; groups must be inferred from row
content. Every prior attempt used TF-IDF word+char cosine + average linkage
(tmp/257). This experiment asks whether clustering the *OOF logit signature*
of each row recovers the true prompt groups better, which would be deployable
because the Kaggle kernel also emits per-row logits.

Both clusterings are label-free (logits are model scores, not true labels).
The check is a diagnostic on the 2699 official rows: ARI against the true
``prompt_id`` partition and k=2 balanced accuracy of the frozen deployable
v47/v50 prediction under each inferred partition. No new signal is promoted;
no notebook, ledger or submission is touched.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/578_logit_group_inference.py  # doctest: +SKIP
    method=tfidf n_groups=150 ari=0.9248 k2_base=0.7215 k2_v47=0.7466 k2_v50=0.6072
    method=logit n_groups=150 ari=-0.0025 k2_base=0.6096 k2_v47=0.6371 k2_v50=0.5095
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "assets" / "outputs"
warnings.filterwarnings("ignore")

import canonical_gate as cg  # noqa: E402


def load_mod(alias: str, filename: str) -> object:
    """Import a helper module from tmp/ by filename.

    Args:
        alias: import alias for the module.
        filename: file name under ``tmp/``.

    Returns:
        Imported module object.

    Examples::

        >>> m = load_mod('m257', '257_pb115_inferred_groups.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cluster_logits(sig: np.ndarray, n_groups: int) -> np.ndarray:
    """Average-linkage cluster rows by cosine distance of OOF logit vectors.

    Args:
        sig: (N, K) finite float logit matrix in CLASSES order.
        n_groups: requested number of clusters.

    Returns:
        Integer cluster label per row.

    Examples::

        >>> cluster_logits(np.eye(3), 2).shape  # doctest: +SKIP
        (3,)
    """
    s = sig - sig.mean(axis=1, keepdims=True)
    s = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-12)
    sim = s @ s.T
    dist = np.clip(1.0 - sim, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    return fcluster(linkage(squareform(dist, checks=False), method="average"),
                    n_groups, criterion="maxclust") - 1


def main() -> None:
    """Run the TF-IDF vs logit clustering comparison on official rows.

    Returns:
        None; prints one line per method and writes an atomic meta JSON.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m257 = load_mod("m257_578", "257_pb115_inferred_groups.py")
    m504 = load_mod("m504_578", "504_v47_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k]
                for k in sorted(base["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    v47 = zbase + 0.02671 * fam + 0.07963 * glm
    pc = np.bincount(v47.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    raw = -np.log(np.clip(pc, 1e-4, 1.0))
    raw -= raw.mean()
    preds = {"base": zbase.argmax(1), "v47": v47.argmax(1),
             "v50": (v47 + 3.0 * raw[None, :]).argmax(1)}
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y = ctx["y"]
    g_true = np.array([ctx["train"]["prompt_id"].iloc[i] for i in range(ctx["N"])])
    report: dict[str, object] = {}
    for n_groups in (120, 150, 180):
        tfidf = m257.infer_groups(texts, n_groups)
        li = cluster_logits(v47, n_groups)
        logit = [np.where(li == c)[0] for c in np.unique(li)]
        report[str(n_groups)] = {}
        for method, groups in (("tfidf", tfidf), ("logit", logit)):
            lab = np.empty(ctx["N"], dtype=int)
            for ci, g in enumerate(groups):
                lab[g] = ci
            ari = float(adjusted_rand_score(g_true, lab))
            row: dict[str, object] = {"ari": ari}
            for name, p in preds.items():
                vals = [balanced_accuracy_score(
                    y[m504.sample_k(groups, s, 2)], p[m504.sample_k(groups, s, 2)])
                    for s in range(8000, 8016)]
                row[f"k2_{name}"] = float(np.mean(vals))
            report[str(n_groups)][method] = row
            print(f"method={method} n_groups={n_groups} ari={ari:.4f} "
                  f"k2_base={row['k2_base']:.4f} k2_v47={row['k2_v47']:.4f} "
                  f"k2_v50={row['k2_v50']:.4f}", flush=True)
    p = OUT / "logit_group_inference_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
