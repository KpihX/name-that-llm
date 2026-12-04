#!/usr/bin/env python3
"""Fit the deployable PB-115 head on ALL 2699 official train rows.

Deployment counterpart of tmp/249_pb115_oof.py (which refits inside
prompt-disjoint folds for the leakage-free CV gate).  Exact public recipe:
StandardScaler + LogisticRegression(C=0.025, class_weight='balanced',
max_iter=2000) at weight 0.55 plus three LGBMClassifiers (220 trees, lr 0.03,
15 leaves, seeds 42/1042/2042) at weight 0.45; p = 0.55*LR + 0.45*mean(LGB).

Light CPU only (2699 x 115): run with OMP_NUM_THREADS=1.

The three LGB boosters are exported as LIGHTGBM TEXT MODELS with all
prediction-irrelevant statistics (leaf_weight, leaf_count, internal_value,
internal_weight, internal_count, split_gain) zeroed and the remaining floats
rounded, then LZMA-compressed and base64-encoded.  tree_sizes is recomputed so
`lgb.Booster(model_str=...)` reloads them exactly.  This is ~0.87 MB/seed
instead of ~3.6 MB/seed, keeping the whole embedded head under 3 MB, with
max probability deviation ~2e-8 from the original boosters.

Output assets/outputs/pb115_deploy_head.json -- a base64 envelope.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import lzma
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 1042, 2042)
BLEND_LR, BLEND_LGB = 0.55, 0.45
MAX_PAYLOAD_CHARS = 3 * 1024 * 1024
ZERO_KEYS = (
    "leaf_weight=",
    "leaf_count=",
    "internal_value=",
    "internal_weight=",
    "internal_count=",
    "split_gain=",
)


def _load_oof_module():
    path = ROOT / "tmp" / "249_pb115_oof.py"
    spec = importlib.util.spec_from_file_location("pb115_oof_249", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fit(X: np.ndarray, y: np.ndarray):
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.025, class_weight="balanced", max_iter=2000)
    lr.fit(scaler.transform(X), y)
    boosters = []
    for seed in SEEDS:
        t0 = time.time()
        model = LGBMClassifier(
            objective="multiclass",
            num_class=len(np.unique(y)),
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
            n_jobs=1,
        )
        model.fit(X, y)
        boosters.append(model.booster_)
        print(f"  LGB seed {seed} fitted in {time.time() - t0:.1f}s", flush=True)
    return scaler, lr, boosters


def predict_prob(scaler, lr, boosters, X):
    p_lr = lr.predict_proba(scaler.transform(X))
    p_lgb = np.mean([b.predict(X) for b in boosters], axis=0)
    return BLEND_LR * p_lr + BLEND_LGB * p_lgb


def _compact_model_string(booster) -> str:
    model = booster.model_to_string()
    cut = model.index("\nTree=0\n")
    header, body = model[:cut], model[cut:]
    blocks = [b for b in re.split(r"(?=\nTree=\d+\n)", body) if b.strip()]

    def edit(line: str) -> str:
        if "=" not in line:
            return line
        key, vals = line.split("=", 1)
        if key + "=" in ZERO_KEYS:
            return key + "=" + " ".join(["0"] * len(vals.split()))
        if key + "=" == "leaf_value=":
            return key + "=" + " ".join(f"{float(x):.8g}" for x in vals.split())
        if key + "=" == "feature_infos=":
            out = []
            for x in vals.split():
                try:
                    out.append(f"{float(x):.6g}")
                except ValueError:
                    out.append(x)
            return key + "=" + " ".join(out)
        return line

    compact_blocks = ["\n".join(edit(ln) for ln in b.splitlines()) + "\n" for b in blocks]
    sizes = " ".join(str(len(b.encode("utf-8"))) for b in compact_blocks)
    header = re.sub(r"tree_sizes=.*", "tree_sizes=" + sizes, header)
    return header + "".join(compact_blocks)


def _b64_xz(text: str) -> str:
    return base64.b64encode(lzma.compress(text.encode("utf-8"), preset=6)).decode("ascii")


def build_asset(X, y, classes, features, diff_features) -> dict:
    scaler, lr, boosters = fit(X, y)
    proba = predict_prob(scaler, lr, boosters, X)
    asset = {
        "format": "pb115-deploy-head-v1",
        "source": "tmp/249_pb115_oof.py recipe, refit on all 2699 train rows",
        "classes": list(classes),
        "features": list(features),
        "diff_features": list(diff_features),
        "blend": {"lr": BLEND_LR, "lgb": BLEND_LGB, "seeds": list(SEEDS)},
        "deployment": {"blend_weight": 0.35, "max_changed": 0.25, "clip_delta": 3.0},
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "lr": {"C": 0.025, "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist()},
        "lgb_b64_xz": [_b64_xz(_compact_model_string(b)) for b in boosters],
    }
    # The notebook embeds this single string; no Kaggle-only asset file needed.
    canonical = json.dumps(asset, separators=(",", ":")).encode("utf-8")
    envelope = base64.b64encode(lzma.compress(canonical, preset=6)).decode("ascii")
    if len(envelope) > MAX_PAYLOAD_CHARS:
        raise RuntimeError(f"payload {len(envelope)} chars exceeds {MAX_PAYLOAD_CHARS}")
    return {"format": "pb115-deploy-head-envelope-v1", "payload_b64_xz": envelope}, asset, proba


def verify(envelope: dict, X, y, expected_proba):
    raw = json.loads(lzma.decompress(base64.b64decode(envelope["payload_b64_xz"])))
    boosters = [
        lgb.Booster(model_str=lzma.decompress(base64.b64decode(s)).decode("utf-8"))
        for s in raw["lgb_b64_xz"]
    ]
    coef = np.asarray(raw["lr"]["coef"])
    inter = np.asarray(raw["lr"]["intercept"])
    Z = (X - np.asarray(raw["scaler"]["mean"])) / np.asarray(raw["scaler"]["scale"])
    z = Z @ coef.T + inter
    ez = np.exp(z - z.max(1, keepdims=True))
    p_lr = ez / ez.sum(1, keepdims=True)
    p_lgb = np.mean([b.predict(X) for b in boosters], axis=0)
    p = raw["blend"]["lr"] * p_lr + raw["blend"]["lgb"] * p_lgb
    err = float(np.abs(p - expected_proba).max())
    assert err < 1e-6, f"roundtrip probability mismatch {err}"
    return err, float((p.argmax(1) == y).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out", type=Path, default=ROOT / "assets" / "outputs" / "pb115_deploy_head.json"
    )
    ap.add_argument(
        "--meta", type=Path, default=ROOT / "assets" / "outputs" / "pb115_deploy_head_meta.json"
    )
    args = ap.parse_args()
    mod = _load_oof_module()
    X = mod.load_features()
    train = pd.read_csv(ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv")
    classes = mod.CLASSES
    y = np.array([classes.index(m) for m in train["model"]])
    spec = json.loads(
        (ROOT / "assets" / "inputs" / "new_oof5" / "lumibee_prefixb115" / "spec.json").read_text()
    )
    features = spec["features_54"] + spec["features_61"]
    diff_features = spec["diff_features"]
    assert X.shape == (2699, 115) and len(features) == 115
    assert len(diff_features) == 6
    t0 = time.time()
    envelope, _asset, proba = build_asset(X, y, classes, features, diff_features)
    err, in_sample_acc = verify(envelope, X, y, proba)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(envelope, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    meta = {
        "format": "pb115-deploy-head-envelope-v1",
        "n_train_rows": int(len(y)),
        "n_features": int(X.shape[1]),
        "classes": classes,
        "recipe": "StandardScaler + LR(C=0.025,balanced,max_iter=2000) w=0.55 + 3x LGB(220,0.03,15leaves,seeds 42/1042/2042) w=0.45",
        "serialization": "LGB text models with prediction-irrelevant stats zeroed + LZMA + base64; tree_sizes recomputed",
        "payload_b64_xz_chars": len(envelope["payload_b64_xz"]),
        "asset_bytes": args.out.stat().st_size,
        "roundtrip_max_abs_prob_error": err,
        "in_sample_argmax_acc_reference_only": in_sample_acc,
        "fit_seconds": round(time.time() - t0, 1),
        "note": "full-train fit for TEST deployment; CV gate stays prompt-grouped OOF 0.766704",
    }
    mtmp = args.meta.with_name(args.meta.name + ".tmp")
    mtmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    mtmp.replace(args.meta)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
