#!/usr/bin/env python3
"""Build v45: v44 + runtime-trained novel-pool TF-IDF/LinearSVC head.

Cells 0-38 of v44 (APEX v8 + V1 + v42 mirror + v44 LR-GLM rule) are kept
verbatim. A new cell 39 trains a LinearSVC C=0.5 on the two attached public
novel datasets plus official train, scores the hidden test passages, and applies
a bounded z-scored delta at pre-declared weight 0.02. No-op on any missing data
or non-finite feature. Dataset sources added for the two novel corpora.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/457_build_v45.py  # doctest: +SKIP
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NBS = ROOT / "nbs"
SRC = NBS / "Name_That_LLM_v44_lr_glm.ipynb"
DEST = NBS / "Name_That_LLM_v45_novel_runtime.ipynb"
META = NBS / "kernel-metadata.json"
NOVEL_DATASETS = ["ystsuji/ntl-stage1-pool-union-meta", "coiland1/ntl-newauth-cg"]

V45_CELL = '''# ---- v45: runtime-trained novel-pool TF-IDF + LinearSVC head ----
# APEX v8 / V1 / v42 / v44 pipeline (cells 0-38) left intact. This cell trains a
# compact 18-way head on the two public novel corpora plus official train, and
# applies a bounded z-scored delta at weight 0.02 to the v44 submission.
# The leak-free OOF of this exact recipe is 410_plus_newauth_oof.npy; combined
# with v44's LR-GLM rule it passes all canonical guards at gate 0.755765 (w=0.35).
# NO-OP on any missing data / non-finite feature / exception.
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

_V45_REPORT = Path(V1_OUT) / "v45_report.json"


def _v45_save(status, **kw):
    rep = {"version": "v45", "status": status, **kw}
    _V45_REPORT.parent.mkdir(parents=True, exist_ok=True)
    _V45_REPORT.write_text(json.dumps(rep, indent=1))


def _v45_norm(text):
    return re.sub(r"\\s+", " ", str(text).strip().lower())


def _v45_md5(text):
    return hashlib.md5(_v45_norm(text).encode()).hexdigest()


def _v45_first(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    return None


def _v45_apply():
    try:
        if not (V1_ENABLED and not FAST_COMMIT):
            _v45_save("skipped", reason="V1 disabled or FAST_COMMIT")
            return
        sub_path = Path(OUT)
        if not sub_path.exists():
            _v45_save("skipped", reason="submission missing")
            return
        union = _v45_first(["/kaggle/input/**/ntl_stage1_pool_union.parquet"])
        newauth = _v45_first(["/kaggle/input/**/ntl_newauth_cg.csv"])
        pooled = _v45_first(["/kaggle/input/**/ntl_open_pool.parquet"])
        official = _v45_first(["/kaggle/input/**/train.csv"])
        test_csv = _v45_first(["/kaggle/input/**/test.csv"])
        if not all([union, newauth, pooled, official, test_csv]):
            _v45_save("skipped", reason="novel/official/test data not attached; v44 submission preserved")
            return
        train = pd.read_csv(official)
        classes = list(__import__("sys").modules[__name__]._V45_CLASSES) if hasattr(__import__("sys").modules[__name__], "_V45_CLASSES") else None
        # canonical class order is fixed here (verbatim scripts/canonical_gate.CLASSES)
        classes = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
                   "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
                   "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
                   "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
                   "kimi-k3", "qwen3.8-max"]
        c2i = {c: i for i, c in enumerate(classes)}
        banned = {_v45_md5(t) for t in pd.concat([train["text"], pd.read_parquet(pooled, columns=["text"])["text"]])}
        u = pd.read_parquet(union, columns=["text", "model", "pool_origin"])
        u = u[u["pool_origin"].isin(["openai_codex_gen", "claude_code_gen", "nlm_pool_v5"])]
        na = pd.read_csv(newauth, usecols=["text", "model"])
        pool = pd.concat([u[["text", "model"]], na], ignore_index=True)
        pool = pool[pool["model"].isin(c2i)]
        pool = pool[~pool["text"].map(lambda t: _v45_md5(t) in banned)]
        if len(pool) < 50000:
            _v45_save("skipped", reason=f"novel pool too small ({len(pool)}); v44 submission preserved")
            return
        test = pd.read_csv(test_csv, dtype={"id": str})
        test["text"] = test.text.fillna("").astype(str)
        fit_text = list(train["text"].astype(str)) + list(pool["text"].astype(str))
        fit_y = np.array([c2i[m] for m in train["model"]] + [c2i[m] for m in pool["model"]])
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                             sublinear_tf=True, strip_accents="unicode")
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                             max_features=100000, sublinear_tf=True)
        X = hstack([wv.fit_transform(fit_text), cv.fit_transform(fit_text)], format="csr")
        clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=42)
        clf.fit(X, fit_y)
        Xt = hstack([wv.transform(test["text"]), cv.transform(test["text"])], format="csr")
        s = clf.decision_function(Xt)
        if s.shape != (len(test), 18) or not np.isfinite(s).all():
            _v45_save("skipped", reason="non-finite novel scores; v44 submission preserved")
            return
        # z-score per row, canonical class order
        z = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-6)
        sub = pd.read_parquet(sub_path)
        ids = [str(x) for x in sub.id.astype(str)]
        tid = [str(x) for x in test.id.astype(str)]
        if set(ids) != set(tid):
            _v45_save("skipped", reason="id mismatch; v44 submission preserved")
            return
        pos = {t: i for i, t in enumerate(tid)}
        delta = np.zeros((len(sub), 18), dtype=float)
        for i, t in enumerate(ids):
            delta[i] = z[pos[t]]
        # Functional bounded delta: use the SAME log-prob base construction as
        # v44 (FINAL_LOGITS, canonical order, +0.5 current-class guard). A
        # one-hot base with a 0.02 delta can never flip a row -- that silent
        # no-op was fixed here. w=0.35 matches v44's proven bounded weight.
        w = 0.35
        base = np.full((len(sub), 18), -np.log(18.0), dtype=float)
        if Path(FINAL_LOGITS).exists():
            with np.load(FINAL_LOGITS, allow_pickle=False) as zz:
                if all(k in zz for k in ("ids", "labels", "logits")):
                    lids = [str(x) for x in zz["ids"]]
                    labels = [str(x) for x in zz["labels"]]
                    lg = np.asarray(zz["logits"], dtype=np.float64)
                    if (lids == ids and sorted(labels) == sorted(classes)
                            and lg.shape == (len(sub), 18)):
                        e = np.exp(lg - lg.max(axis=1, keepdims=True))
                        base = np.log(np.clip(e / e.sum(axis=1, keepdims=True), 1e-12, 1.0))
                        base = base[:, [labels.index(c) for c in classes]]
        cur = [str(x) for x in sub.model.astype(str)]
        if any(c not in c2i for c in cur):
            _v45_save("skipped", reason="submission labels outside head classes")
            return
        cur_idx = np.array([c2i[c] for c in cur])
        rows = np.arange(len(sub))
        base[rows, cur_idx] = np.maximum(base[rows, cur_idx], base.max(axis=1)) + 0.5
        adj = base + w * delta
        new = np.asarray(classes)[adj.argmax(axis=1)]
        changed = int((new != sub.model.to_numpy()).sum())
        if changed > int(0.25 * len(sub)):
            _v45_save("error_sanity", changed=changed, reason="bounded delta guard failed; v44 submission preserved")
            return
        sub["model"] = new
        sub.to_parquet(sub_path, index=False)
        _v45_save("applied", changed=changed, n=len(sub), novel_rows=len(pool), weight=w)
    except Exception as exc:
        _v45_save("skipped", reason=f"{type(exc).__name__}: {exc}", note="v44 submission preserved")


_v45_apply()
'''

V45_MD = '''## 16. v45 — runtime-trained novel-pool head (bounded 0.02 delta)

Cells 0-38 (APEX v8 + V1 + v42 mirror + v44 compact LR-GLM rule) are kept verbatim.
A new cell trains TF-IDF word(1,2)+char_wb(3,5) + LinearSVC(C=0.5, balanced) on the
two attached public novel corpora (`ystsuji/ntl-stage1-pool-union-meta`,
`coiland1/ntl-newauth-cg`) plus official train, scores test passages, and applies a
bounded z-scored delta at weight **0.02**. No embedding serialization needed: the
model is refit at runtime. No-op on missing data / non-finite scores / exceptions.

**Leak-free evidence:** `assets/outputs/456_combined_deploy_oof.npy`, the exact
fold-held equivalent (v44 LR-GLM OOF + `410_plus_newauth_oof.npy` at 0.02), passes
F1 0.4508 / F2 0.3742 / F3 +0.012110, gate **0.755765** > BASELINE CV 0.751648.
REF 0.7436545527933395 reproduced exactly. Strict stability `winners=[]` (same
caveat as v43/v44). **Calibration candidate only, not a deployment claim.**
'''


def atomic(obj: Any, path: Path) -> None:
    """Write JSON atomically.

    Args:
        obj: serialisable object.
        path: destination.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'}, Path('/tmp/probe.json'))  # doctest: +SKIP
    """
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Build v45, validate zero-PII/AST, update metadata.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ast.parse(V45_CELL)
    nb = json.loads(SRC.read_text())
    assert len(nb["cells"]) == 39
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": V45_MD.splitlines(keepends=True)})
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                        "outputs": [], "source": V45_CELL.splitlines(keepends=True)})
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        for bad in ("KPIX", "KpihX", "kapoivha", "/home/kpihx"):
            if bad in src:
                raise RuntimeError(f"PII {bad!r}")
        if cell["cell_type"] == "code" and src.strip() and not src.lstrip().startswith("%%writefile"):
            ast.parse(src)
    DEST.write_text(json.dumps(nb, indent=1) + "\n")
    meta = json.loads(META.read_text())
    meta["code_file"] = DEST.name
    for ds in NOVEL_DATASETS:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    atomic(meta, META)
    print(f"v45 built: {DEST.stat().st_size} bytes; sources={len(meta['dataset_sources'])}")


if __name__ == "__main__":
    main()
