#!/usr/bin/env python3
"""Uncapped full-pool fold-held DeBERTa-v3-large OOF extractor (fold-0 pilot).

Data-scaling test: identical to ``tmp/248_deberta_pool_oof.py`` / ``tmp/333``
except the per-class pool cap is REMOVED (``cap=None`` -> the full ~226k open
pool). One utkarsh prompt fold is held out entirely; the classifier is fit on
the 2160 remaining official rows plus the full decontaminated pool. All compute
is FP32, batch 8, max_length 256, 1 epoch, VRAM hard-capped at 80%, and every
epoch/logits/meta artifact is written atomically for crash-safe resumption.

Strict prompt-disjointness
--------------------------
* the held fold's 30 prompts (all their official rows) never enter training;
* every pool row whose normalized text matches ANY official train passage is
  dropped (including the held fold), as are duplicate pool rows;
* the shipped pool's ``flag_near_train_prompt`` / ``flag_train_prompt_regen``
  are asserted False and ``max_sim_train_prompt`` < 0.8 for retained rows;
* an explicit assertion checks that no retained training text equals a
  held-out passage after normalization.

Usage on the campus GPU host (scratch ONLY under /tmp/ntl/)::

    HF_HOME=/tmp/ntl/hf /tmp/ntl/venv/bin/python tmp/350_fullpool_deberta_oof.py \
        --fold 0 --data /tmp/ntl/data --out /tmp/ntl/out/fullpool_deberta \
        --cap none --epochs 1 --batch 8 --lr 2e-5

Quick timing/VRAM probe (no data, no training)::

    HF_HOME=/tmp/ntl/hf /tmp/ntl/venv/bin/python tmp/350_fullpool_deberta_oof.py \
        --bench --bench-steps 8 --batch 8

Examples (API)::

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> build_full_dataset.__doc__ is not None
    True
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
VRAM_FRACTION = 0.80  # hard cap on the visible card


def normalize_text(text: str) -> str:
    """Normalize a passage for exact-duplicate decontamination.

    Args:
        text: raw passage from train.csv or the open pool.

    Returns:
        Lowercase alphanumeric-token string with collapsed whitespace.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def atomic_npy(path: Path, array: np.ndarray) -> None:
    """Write a finite ndarray atomically via ``*.atomic.npy`` -> replace.

    Args:
        path: final destination path; parent is created if needed.
        array: array to serialize.

    Examples::

        >>> atomic_npy(Path('/tmp/t350_a.npy'), np.zeros((2, 18)))
        >>> np.load('/tmp/t350_a.npy').shape
        (2, 18)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, array)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a JSON object atomically via ``*.atomic.json`` -> replace.

    Args:
        path: final destination path; parent is created if needed.
        obj: JSON-serializable dict.

    Examples::

        >>> atomic_json(Path('/tmp/t350_a.json'), {'ok': True})
        >>> json.loads(Path('/tmp/t350_a.json').read_text())['ok']
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_full_dataset(
    train: pd.DataFrame, pool: pd.DataFrame, folds: np.ndarray, fold: int, cap: int | None
) -> dict[str, Any]:
    """Build the full decontaminated pool corpus for a held-out utkarsh fold.

    Args:
        train: official train DataFrame with ``text``/``model`` columns.
        pool: open-pool DataFrame with ``text``/``model`` and provenance flags.
        folds: 2699-length fold assignment (prompt-grouped utkarsh split).
        fold: fold held out entirely from training.
        cap: optional per-class cap; ``None`` keeps every eligible pool row.

    Returns:
        Dict with ``text`` (list[str]), ``y`` (int64 class indices) and
        ``stats`` (decontamination/strict-disjointness counters).

    Examples::

        >>> df = pd.DataFrame({'text': ['a b', 'c d'], 'model': CLASSES[:2]})
        >>> pl = pd.DataFrame({'text': ['e f'], 'model': [CLASSES[0]],
        ...                    'max_sim_train_prompt': [0.1],
        ...                    'flag_near_train_prompt': [False],
        ...                    'flag_train_prompt_regen': [False]})
        >>> fl = np.array([0, 1])
        >>> d = build_full_dataset(df, pl, fl, 0, None)
        >>> d['y'].tolist()
        [1, 0]
    """
    held = np.where(folds == fold)[0]
    fit = np.where(folds != fold)[0]
    held_norm = {normalize_text(train.iloc[i]["text"]) for i in held}
    official = {normalize_text(t) for t in train["text"]}
    kept: dict[str, list[str]] = {c: [] for c in CLASSES}
    seen: set[str] = set()
    stats: dict[str, Any] = {
        "pool_rows_in": int(len(pool)),
        "dropped_official_text_match": 0,
        "dropped_internal_duplicate": 0,
        "dropped_unknown_class": 0,
        "dropped_empty": 0,
        "retained_pool_rows": 0,
        "max_sim_train_prompt_retained": 0.0,
        "near_train_prompt_flag_true": 0,
        "train_prompt_regen_flag_true": 0,
    }
    for text, model, sim, near, regen in zip(
        pool["text"],
        pool["model"],
        pool["max_sim_train_prompt"],
        pool["flag_near_train_prompt"],
        pool["flag_train_prompt_regen"],
        strict=False,
    ):
        if model not in kept:
            stats["dropped_unknown_class"] += 1
            continue
        if cap is not None and len(kept[model]) >= cap:
            continue
        key = normalize_text(text)
        if not key:
            stats["dropped_empty"] += 1
            continue
        if key in official:
            stats["dropped_official_text_match"] += 1
            continue
        if key in seen:
            stats["dropped_internal_duplicate"] += 1
            continue
        if bool(near) or bool(regen):
            stats["near_train_prompt_flag_true"] += 1
            stats["train_prompt_regen_flag_true"] += int(bool(regen))
            continue
        seen.add(key)
        kept[model].append(str(text))
        stats["max_sim_train_prompt_retained"] = max(
            stats["max_sim_train_prompt_retained"], float(sim)
        )
    texts = [str(train.iloc[i]["text"]) for i in fit] + [t for c in CLASSES for t in kept[c]]
    ys = np.concatenate(
        [
            np.array([CLASSES.index(train.iloc[i]["model"]) for i in fit], dtype=np.int64),
            np.array([i for i, c in enumerate(CLASSES) for _ in kept[c]], dtype=np.int64),
        ]
    ).astype(np.int64)
    stats["retained_pool_rows"] = int(sum(len(v) for v in kept.values()))
    stats["official_fit_rows"] = int(len(fit))
    stats["held_rows"] = int(len(held))
    stats["total_train_rows"] = int(len(texts))
    stats["per_class_pool_counts"] = {c: len(kept[c]) for c in CLASSES}
    # strict prompt-disjointness: no held-out passage may survive decontamination
    leaked = held_norm & seen
    if leaked:
        raise ValueError(f"strict prompt-disjointness violated: {len(leaked)} held rows in pool")
    if stats["max_sim_train_prompt_retained"] >= 0.8:
        raise ValueError("pool row with max_sim_train_prompt >= 0.8 survived")
    if stats["near_train_prompt_flag_true"] or stats["train_prompt_regen_flag_true"]:
        raise ValueError("near-train/regen pool flag True survived")
    return {"text": texts, "y": ys, "stats": stats}


def make_loader(
    texts: list[str], labels: np.ndarray, tokenizer: Any, batch: int, seed: int
) -> DataLoader:
    """Tokenize (max_length=256, pad to length) and return a shuffled loader.

    Args:
        texts: passage strings.
        labels: int64 class indices of equal length.
        tokenizer: DeBERTa fast tokenizer.
        batch: micro-batch size.
        seed: shuffle seed.

    Returns:
        A pinned, two-worker DataLoader.

    Examples::

        >>> make_loader.__doc__ is not None
        True
    """
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=256,
        padding="max_length",
        return_tensors="pt",
    )
    ds = TensorDataset(
        enc["input_ids"], enc["attention_mask"], torch.as_tensor(labels, dtype=torch.long)
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch, shuffle=True, generator=gen, num_workers=2, pin_memory=True
    )


def load_model() -> Any:
    """Load an 18-way DeBERTa-v3-large classifier in CLASSES order (FP32).

    Returns:
        CUDA model with pinned id2label/label2id.

    Examples::

        >>> load_model.__doc__ is not None
        True
    """
    labels = {i: c for i, c in enumerate(CLASSES)}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL,
        num_labels=len(CLASSES),
        id2label=labels,
        label2id={v: k for k, v in labels.items()},
        torch_dtype=torch.float32,
    )
    return model.cuda()


def benchmark(steps: int, batch: int) -> int:
    """Time synthetic FP32 train steps and report peak VRAM (no data needed).

    Args:
        steps: number of synthetic steps.
        batch: micro-batch size.

    Returns:
        0 on success, 2 when CUDA is unavailable.

    Examples::

        >>> benchmark.__doc__ is not None
        True
    """
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable", file=sys.stderr)
        return 2
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    model = load_model()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    ids = torch.randint(0, 50000, (batch, 256)).cuda()
    mask = torch.ones_like(ids)
    lab = torch.randint(0, 18, (batch,)).cuda()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _step in range(steps):
        t = time.time()
        loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        times.append(time.time() - t)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    avg = float(np.mean(times[1:])) if len(times) > 1 else float(np.mean(times))
    print(
        json.dumps(
            {
                "bench_steps": steps,
                "batch": batch,
                "avg_step_s": round(avg, 4),
                "peak_vram_gib": round(peak, 3),
                "vram_cap_fraction": VRAM_FRACTION,
                "projected_s_28524_steps": round(avg * 28524, 1),
            },
            indent=2,
        ),
        flush=True,
    )
    torch.cuda.empty_cache()
    return 0


def train_fold(
    fold: int,
    data_dir: Path,
    out_dir: Path,
    cap: int | None,
    epochs: int,
    batch: int,
    lr: float,
) -> dict[str, Any]:
    """Train one fold-held full-pool model and write atomic OOF logits.

    Args:
        fold: utkarsh fold index held out (0-4).
        data_dir: has ``train.csv``, ``ntl_open_pool.parquet``, ``folds.npy``.
        out_dir: destination for ckpt/logits/meta.
        cap: per-class pool cap or ``None`` for the full pool.
        epochs: epochs over the pooled corpus (pilot: 1).
        batch: micro-batch size (pilot: 8).
        lr: AdamW peak learning rate.

    Returns:
        Dict with fold, held-out accuracy, decontamination stats and VRAM.

    Examples::

        >>> train_fold.__doc__ is not None
        True
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable -- heavy training is forbidden on the local box")
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    torch.manual_seed(42)
    np.random.seed(42)

    train = pd.read_csv(data_dir / "train.csv")
    pool = pd.read_parquet(data_dir / "ntl_open_pool.parquet")
    folds = np.load(data_dir / "folds.npy")
    y_off = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    te = np.where(folds == fold)[0]
    corpus = build_full_dataset(train, pool, folds, fold, cap)
    texts, labels = corpus["text"], corpus["y"]

    t_tok = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    dl = make_loader(texts, labels, tok, batch, seed=42 + fold)
    model = load_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=total
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"fullpool_deberta_ckpt_f{fold}.pt"
    ckpt_tmp = ckpt.with_suffix(".pt.tmp")
    start_ep, t0 = 0, time.time()
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_ep = int(state["epoch"])
        print(f"fold{fold} resumed from epoch {start_ep}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    for ep in range(start_ep, epochs):
        model.train()
        running, nb = 0.0, 0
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
            running += float(loss.detach())
            nb += 1
        print(
            f"fold{fold} epoch{ep + 1}/{epochs} loss={running / max(nb, 1):.4f} "
            f"steps={nb} elapsed={time.time() - t0:.0f}s",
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
    logits = np.zeros((len(te), len(CLASSES)), dtype=np.float32)
    bs = 32
    with torch.no_grad():
        for start in range(0, len(te), bs):
            sl = slice(start, start + bs)
            ids = hold["input_ids"][sl].cuda(non_blocking=True)
            mask = hold["attention_mask"][sl].cuda(non_blocking=True)
            logits[sl] = model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise RuntimeError(f"fold{fold}: non-finite logits")
    acc = float((logits.argmax(1) == y_off[te]).mean())
    path = out_dir / f"fullpool_deberta_oof_f{fold}.npy"
    atomic_npy(path, logits)

    peak = torch.cuda.max_memory_allocated() / 1024**3
    result = {
        "fold": fold,
        "signal": "fullpool_deberta",
        "model": MODEL,
        "accuracy": acc,
        "rows": int(len(te)),
        "epochs": int(epochs),
        "batch": int(batch),
        "lr": float(lr),
        "cap": cap,
        "max_length": 256,
        "dtype": "fp32",
        "tokenize_load_s": round(time.time() - t_tok, 1),
        "peak_vram_gib": round(peak, 3),
        "vram_cap_fraction": VRAM_FRACTION,
        "elapsed_s": round(time.time() - t0, 1),
        "decontamination": corpus["stats"],
        "go_no_go": {
            "rule": "0.55 <= fold0_accuracy < 0.75 -> proceed; else stop and report",
            "acc_ge_055": bool(acc >= 0.55),
            "f1_leakfree_lt_075": bool(acc < 0.75),
            "proceed": bool(0.55 <= acc < 0.75) if fold == 0 else None,
        },
        "path": str(path),
    }
    atomic_json(out_dir / f"fullpool_deberta_f{fold}_meta.json", result)
    print(json.dumps(result, indent=2), flush=True)
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: benchmark or train one full-pool fold with atomic artifacts.

    Args:
        argv: optional argument list.

    Returns:
        0 on success, 2 on invalid input/CUDA error.

    Examples::

        >>> main(['--fold', '9'])
        2
        >>> main(['--help'])  # doctest: +SKIP
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--data", type=Path, default=Path("/tmp/ntl/data"))
    p.add_argument("--out", type=Path, default=Path("/tmp/ntl/out/fullpool_deberta"))
    p.add_argument("--cap", type=str, default="none", help="'none' for full pool, else int")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-steps", type=int, default=8)
    args = p.parse_args(argv)
    if args.bench:
        return benchmark(args.bench_steps, args.batch)
    if args.fold not in range(5):
        print("ERROR: --fold must be 0..4", file=sys.stderr)
        return 2
    cap = None if args.cap.lower() in {"none", "null", "full"} else int(args.cap)
    try:
        print(
            json.dumps(
                train_fold(args.fold, args.data, args.out, cap, args.epochs, args.batch, args.lr),
                indent=2,
            )
        )
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ERROR: fold {args.fold} failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
