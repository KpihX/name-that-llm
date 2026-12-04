#!/usr/bin/env python3
"""Fold-held DeBERTa-v3-large OOF extractor trained on the decontaminated open pool.

Each utkarsh fold is held out entirely (all 30 of its prompts); the model is
trained on the 2160 remaining official rows plus a decontaminated, class-capped
subset of the 226k open pool. The resulting (2699, 18) logit matrix is a genuine
new candidate signal for the canonical k=2 gate and the F1/F2/F3 guard.

Usage on a campus GPU host::

    /tmp/ntl/venv/bin/python tmp/248_deberta_pool_oof.py --fold 0 \
        --data /tmp/ntl/data --out /tmp/ntl/out

Examples (API)::

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> build_dataset(train, pool, cap=2000)['pool'].shape
    (36000, 18)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
MODEL = "microsoft/deberta-v3-large"


def normalize_text(text: str) -> str:
    """Normalize a passage for exact-duplicate decontamination.

    Args:
        text: raw passage string from train.csv or the open pool.

    Returns:
        Lowercase alphanumeric-token string with collapsed whitespace.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def build_dataset(train: pd.DataFrame, pool: pd.DataFrame, cap: int = 2000) -> dict[str, Any]:
    """Build decontaminated train/pool arrays with balanced class caps.

    Pool rows whose normalized text matches any official train passage are
    removed, as are duplicate pool rows. The remainder is capped at ``cap``
    rows per class so the 18 balanced-accuracy categories stay balanced.

    Args:
        train: official train DataFrame with ``text`` and ``model`` columns.
        pool: open-pool DataFrame with ``text`` and ``model`` columns.
        cap: maximum pool passages retained per model class.

    Returns:
        Dict with ``text`` (list[str]) and ``y`` (int ndarray) for the pooled
        training rows; pool text is deduplicated against official train.

    Examples::

        >>> d = build_dataset(train, pool, cap=10)
        >>> len(d['text']) == len(d['y'])
        True
        >>> set(np.unique(d['y'])).issubset(set(range(18)))
        True
    """
    official = {normalize_text(t) for t in train["text"]}
    kept: dict[str, list[str]] = {c: [] for c in CLASSES}
    seen: set[str] = set()
    for text, model in zip(pool["text"], pool["model"], strict=False):
        if model not in kept or len(kept[model]) >= cap:
            continue
        key = normalize_text(text)
        if not key or key in official or key in seen:
            continue
        seen.add(key)
        kept[model].append(str(text))
    texts = [t for c in CLASSES for t in kept[c]]
    ys = np.array([i for i, c in enumerate(CLASSES) for _ in kept[c]], dtype=np.int64)
    return {"text": texts, "y": ys}


def train_fold(
    fold: int,
    data_dir: Path,
    out_dir: Path,
    cap: int,
    epochs: int,
    batch: int,
    lr: float,
) -> dict[str, Any]:
    """Train one fold-held DeBERTa model and save atomic OOF logits.

    Args:
        fold: utkarsh fold index (0-4) held out from training.
        data_dir: directory holding ``train.csv``, ``ntl_open_pool.parquet``
            and ``folds.npy``.
        out_dir: destination for ``deberta_pool_oof_f{fold}.npy`` and a JSON
            checkpoint with the fold's held-out accuracy.
        cap: per-class pool row cap passed to ``build_dataset``.
        epochs: number of training epochs over the pooled corpus.
        batch: per-device micro-batch size.
        lr: AdamW peak learning rate.

    Returns:
        Dict with fold index, held-out argmax accuracy, row count and output
        path. The logits file is written atomically via ``*.tmp`` -> replace.

    Examples::

        >>> train_fold(0, Path('/tmp/ntl/data'), Path('/tmp/ntl/out'), 2000, 2, 16, 2e-5)['fold']
        0
        >>> np.load('/tmp/ntl/out/deberta_pool_oof_f0.npy').shape
        (540, 18)
    """
    torch.manual_seed(42)
    np.random.seed(42)
    train = pd.read_csv(data_dir / "train.csv")
    pool = pd.read_parquet(data_dir / "ntl_open_pool.parquet")
    folds = np.load(data_dir / "folds.npy")
    y_off = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]

    corpus = build_dataset(train, pool, cap=cap)
    texts = [str(train.iloc[i]["text"]) for i in tr] + corpus["text"]
    labels = np.concatenate([y_off[tr], corpus["y"]]).astype(np.int64)

    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=18, torch_dtype=torch.float32
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=total
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"deberta_pool_ckpt_f{fold}.pt"
    ckpt_tmp = out_dir / f"deberta_pool_ckpt_f{fold}.pt.tmp"
    start_ep, t0 = 0, time.time()
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_ep = int(state["epoch"])
        print(f"fold{fold} resumed from epoch {start_ep}", flush=True)
    model.train()
    for ep in range(start_ep, epochs):
        for ids, mask, lab in dl:
            ids, mask, lab = (
                ids.cuda(non_blocking=True),
                mask.cuda(non_blocking=True),
                lab.cuda(non_blocking=True),
            )
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            opt.step()
            sched.step()
        epoch_loss = float(loss.detach())
        print(
            f"fold{fold} epoch{ep + 1}/{epochs} loss={epoch_loss:.4f} elapsed={time.time() - t0:.0f}s",
            flush=True,
        )
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep + 1,
            },
            ckpt_tmp,
        )
        os.replace(ckpt_tmp, ckpt)

    model.eval()
    hold = tok(
        [str(train.iloc[i]["text"]) for i in te],
        truncation=True,
        max_length=256,
        padding="max_length",
        return_tensors="pt",
    )
    logits = np.zeros((len(te), 18), dtype=np.float32)
    bs = 32
    with torch.no_grad():
        for start in range(0, len(te), bs):
            sl = slice(start, start + bs)
            ids = hold["input_ids"][sl].cuda()
            mask = hold["attention_mask"][sl].cuda()
            lg = model(input_ids=ids, attention_mask=mask).logits
            logits[sl] = lg.float().cpu().numpy()
    acc = float((logits.argmax(1) == y_off[te]).mean())
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"deberta_pool_oof_f{fold}.npy"
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, logits)
    tmp.replace(path)
    result = {
        "fold": fold,
        "accuracy": acc,
        "rows": int(len(te)),
        "train_rows": int(len(texts)),
        "elapsed_s": round(time.time() - t0, 1),
        "path": str(path),
    }
    (out_dir / f"deberta_pool_f{fold}_meta.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: train one fold and write its OOF logits atomically.

    Args:
        argv: optional argument list (defaults to ``sys.argv[1:]``) with
            ``--fold``, ``--data``, ``--out``, ``--cap``, ``--epochs``,
            ``--batch`` and ``--lr``.

    Returns:
        0 on success; 2 when CUDA is unavailable or inputs are invalid.

    Examples::

        >>> main(['--fold', '0', '--data', '/tmp/ntl/data', '--out', '/tmp/ntl/out'])
        0
        >>> main(['--fold', '9'])
        2
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path("/tmp/ntl/data"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/ntl/out"))
    parser.add_argument("--cap", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable", file=sys.stderr)
        return 2
    if args.fold not in range(5):
        print("ERROR: --fold must be 0..4", file=sys.stderr)
        return 2
    print(
        json.dumps(
            train_fold(args.fold, args.data, args.out, args.cap, args.epochs, args.batch, args.lr),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
