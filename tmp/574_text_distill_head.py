#!/usr/bin/env python3
"""Text-only deployable head distilled from the corrected centered7 ENS label.

The logit-based Ridge distillation (tmp/572) failed the canonical gate. This
tests a genuinely different deployment route: a compact TF-IDF + Logistic
Regression head fitted on train TEXT to predict the permutation-corrected
centered7 ENS argmax. At Kaggle runtime this needs only passage text, so no new
datasets are required. Prompt-disjoint 5-fold cross-fit, pre-declared grids.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/574_text_distill_head.py  # doctest: +SKIP
    C=1.0 oof_ba=0.4xxxx gate=0.7xxxxx
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from scipy.sparse import hstack

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
CS = (0.1, 1.0, 10.0)


def main() -> None:
    """Cross-fit the text head and gate its distilled signal.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    b = cg.baseline(ctx)
    ens = cg.normz(np.load(OUT / "centered7_ensemble_cls_oof.npy"))
    target = ens.argmax(1)
    folds = ctx["folds"]
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    texts = train["text"].astype(str).tolist()
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                         max_features=30000, sublinear_tf=True, min_df=2)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                         max_features=30000, sublinear_tf=True, min_df=2)
    X = hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr()
    report: dict[str, object] = {}
    for c in CS:
        pred = np.zeros(ctx["N"], dtype=int)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
            clf.fit(X[tr], target[tr])
            pred[te] = clf.predict(X[te])
        agree = float(balanced_accuracy_score(target, pred))
        oof = np.zeros((ctx["N"], cg.K))
        for kk in range(cg.K):
            oof[pred == kk, kk] = 1.0
        sig = cg.normz(oof * 2.0 - 0.2)
        g = cg.guarded_accept(sig, f"text_distill_c{c}", ctx, b)
        t = dict(b["signals"])
        t["FAM"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
        t["GLM"] = cg.normz(np.load(OUT / "glm_folded_bias_oof.npy"))
        t["TX"] = sig
        gate, _ = cg.gate_nm(t, ctx)
        report[str(c)] = {"agree_with_target": agree,
                          "guards": bool(g["all_guards_pass"]),
                          "F3": float(g["gain"]), "gate": float(gate)}
        print(f"C={c} agree={agree:.4f} guards={g['all_guards_pass']} "
              f"F3={g['gain']:+.5f} gate={gate:.6f}", flush=True)
    p = OUT / "text_distill_head_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
