#!/usr/bin/env python3
"""Cross-fitted port of the public 0.730 notebooks' sibling-residual / sibling-odds rule.

Source (verbatim mechanisms, extracted from notebook cells with Python, not grep):
  * ``tmp/pubnb_goodpjw_ablate/name-that-llm-paired-lb-ablations-lb-0-730.ipynb``
    cell 14 -> ``pngy_residual.py``: per-family ``Residual`` (typographic + function-word
    features, LR C=0.03 balanced, random_state=166), ``refine()`` with
    strength=0.10, gate=clip((0.65-(top2-top1))/0.65, 0, 1)*strength, mass preserved
    within each family via logsumexp(z[:,cols]) + log(mixed).
  * same notebook cell 37 (and alexchilton cell 39) -> sibling odds:
    delta = _post - base_lp; per family claude-/gpt-/gemini- add
    0.55*clip(within - within.mean(axis=1,keepdims=True), -3, 3); accept the new
    argmax only when it stays in the same family and the base top1-top2 margin < 0.8.

Everything fitted here is fitted on the four OTHER prompt-disjoint utkarsh folds and
applied to the fifth. ``base_lp`` uses the frozen canonical reference weights (no fit),
``_post`` is the already-OOF PB115 log-prob matrix. No evaluated fold's labels are
used to fit its style classifiers; no outer0 tuning, no test data, no Kaggle action.

Writes atomically:
  assets/outputs/sibling_gating_oof.npy          (2699,18) refined log-prob, CLASSES order
  assets/outputs/sibling_gating_residual_oof.npy (2699,18) log_softmax of rule-only delta
  assets/outputs/sibling_gating_oof_meta.json

Usage::

    .venv/bin/python tmp/253_sibling_gating_oof.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

# Published constants from the two 0.730 notebooks. Pre-declared, never tuned here.
STRENGTH = 0.10
GATE_MARGIN = 0.65
ODDS_WEIGHT = 0.55
ODDS_CLIP = 3.0
ODDS_MARGIN = 0.8
STYLE_C = 0.03
STYLE_SEED = 166

MARKERS = (
    ",",
    ".",
    ";",
    ":",
    "!",
    "?",
    "—",
    "–",
    "’",
    "“",
    "”",
    "'",
    '"',
    "(",
    ")",
    "[",
    "]",
    "*",
    "",
    "**",
    " - ",
    "  ",
)
FUNCTIONS = (
    "the",
    "and",
    "but",
    "which",
    "however",
    "therefore",
    "moreover",
    "because",
    "perhaps",
    "might",
    "would",
    "could",
    "should",
    "also",
    "although",
    "overall",
    "finally",
    "we",
    "you",
    "i",
)

WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def features(texts):
    """Published ``pngy_residual.features`` typographic/function-word extractor."""
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [
            np.log1p(len(tokens)),
            np.log1p(len(value)),
            chars / n,
            len(set(lower)) / n,
            lengths.mean(),
            lengths.std(),
            sum(c.isupper() for c in value) / chars,
            sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars,
            sum(c.isspace() for c in value) / chars,
        ]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def family_columns(labels):
    """Published family partition; kimi/qwen are singletons and left untouched."""
    return [
        np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
        for f in ("claude", "gpt", "gemini", "glm")
    ]


def refine(log_probability, evidence, families, strength=STRENGTH):
    """Published mass-preserving intra-family log-odds residual (cell 14)."""
    z = np.asarray(log_probability, dtype=float)
    style = np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((GATE_MARGIN - (top[:, 1] - top[:, 0])) / GATE_MARGIN, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


def fit_style_evidence(x, texts, y, rows_fit, rows_apply, families, labels):
    """Fit the four family classifiers on ``rows_fit`` only; predict ``rows_apply``."""
    evidence = np.ones((len(rows_apply), len(labels)), dtype=float)
    for columns in families:
        if len(columns) < 2:
            continue
        family_idx = columns  # CLASSES-order integer ids used by ``y``
        sel = rows_fit[np.isin(y[rows_fit], family_idx)]
        if len(sel) < 2 or len(np.unique(y[sel])) < 2:
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=STYLE_C, max_iter=500, class_weight="balanced", random_state=STYLE_SEED
            ),
        )
        model.fit(x[sel], y[sel])
        p = model.predict_proba(x[rows_apply])
        for j, cls in enumerate(model.classes_):
            evidence[:, int(cls)] = p[:, j]
    return evidence


def sibling_odds(refined, delta, families, labels):
    """Published sibling-odds decision (cell 37) encoded as a log-prob matrix."""
    adjusted = refined.copy()
    for prefix in ("claude-", "gpt-", "gemini-"):
        group = np.flatnonzero([label.startswith(prefix) for label in labels])
        within = delta[:, group]
        adjusted[:, group] += ODDS_WEIGHT * np.clip(
            within - within.mean(axis=1, keepdims=True), -ODDS_CLIP, ODDS_CLIP
        )
    win = refined.argmax(1)
    other = adjusted.argmax(1)
    fam = np.asarray([label.split("-")[0] for label in labels])
    top = np.sort(refined, axis=1)
    keep = (fam[win] == fam[other]) & ((top[:, -1] - top[:, -2]) < ODDS_MARGIN)
    final = refined.copy()
    final[keep] = adjusted[keep]
    return log_softmax(final, axis=1), int(keep.sum())


def atomic_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)


def build(ctx=None):
    """Return (refined_logp, residual_logp, diagnostics) over all 2699 train rows."""
    ctx = ctx or cg.context()
    labels = cg.CLASSES
    train = ctx["train"]
    y = ctx["y"]
    folds = ctx["folds"]
    texts = train["text"].fillna("").astype(str).to_numpy()
    x = features(texts)
    families = family_columns(labels)

    z = cg.base_z(ctx)
    mixed = sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    base_lp = log_softmax(mixed, axis=1)
    post_lp = np.load(OUT / "pb115_oof_logits.npy")
    if post_lp.shape != base_lp.shape or not np.isfinite(post_lp).all():
        raise ValueError("PB115 OOF matrix is not aligned/finite")
    delta = post_lp - base_lp

    refined = np.zeros_like(base_lp)
    final = np.zeros_like(base_lp)
    changed_odds = 0
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        evidence = fit_style_evidence(x, texts, y, tr, te, families, labels)
        refined[te] = refine(base_lp[te], evidence, families)
        final[te], n = sibling_odds(refined[te], delta[te], families, labels)
        changed_odds += n
        print(f"fold{f} n={len(te)} sibling_odds_changed={n}", flush=True)

    residual = log_softmax(final - base_lp, axis=1)
    diag = {
        "n_rows": int(len(y)),
        "changed_by_residual": int((refined.argmax(1) != base_lp.argmax(1)).sum()),
        "changed_by_sibling_odds": changed_odds,
        "changed_final_vs_base": int((final.argmax(1) != base_lp.argmax(1)).sum()),
        "argmax_ba_base": float((base_lp.argmax(1) == y).mean()),
        "argmax_ba_final": float((final.argmax(1) == y).mean()),
        "outer0_ba_final": float((final[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean()),
        "outer0_ba_residual": float((residual[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean()),
    }
    return final, residual, diag


def main() -> int:
    ctx = cg.context()
    final, residual, diag = build(ctx)
    for name, arr in (
        ("sibling_gating_oof.npy", final),
        ("sibling_gating_residual_oof.npy", residual),
    ):
        a = np.asarray(np.load(OUT / name)) if (OUT / name).exists() else None
        if a is None or not np.array_equal(a, arr):  # pragma: no cover - idempotence guard
            atomic_save(OUT / name, arr)
    meta = {
        "signal": "sibling_gating",
        "source_notebooks": [
            "tmp/pubnb_goodpjw_ablate/name-that-llm-paired-lb-ablations-lb-0-730.ipynb (cells 14, 37)",
            "tmp/pubnb_alexchilton_moved/name-that-llm-0-730-what-moved-the-board.ipynb (cells 16, 39)",
        ],
        "mechanism": "mass-preserving intra-family residual + sibling odds, both cross-fitted",
        "published_constants": {
            "strength": STRENGTH,
            "gate_margin": GATE_MARGIN,
            "odds_weight": ODDS_WEIGHT,
            "odds_clip": ODDS_CLIP,
            "odds_margin": ODDS_MARGIN,
            "style_C": STYLE_C,
            "style_seed": STYLE_SEED,
        },
        "base_lp": "log_softmax of frozen BASE_REFERENCE_WEIGHTS over canonical base_z (no fit)",
        "post_lp": "assets/outputs/pb115_oof_logits.npy (prompt-grouped OOF, exp249)",
        "fit_protocol": "4-folder fit of per-family LR style evidence, applied to held-out fold",
        "shape": list(final.shape),
        "paths": {
            "refined": str(OUT / "sibling_gating_oof.npy"),
            "residual": str(OUT / "sibling_gating_residual_oof.npy"),
        },
        **diag,
    }
    p = OUT / "sibling_gating_oof_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    t.replace(p)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
