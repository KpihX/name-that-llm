#!/usr/bin/env python3
"""Fold-held ModernBERT-large OOF extractor for the NOVEL labeled pool (+ control).

Purpose
-------
Faithful adaptation of ``tmp/333_modernbert_large_pool_oof.py`` (§71, exp333)
to the first genuinely novel labeled pool built by ``tmp/412_build_novel_pool.py``.
One utkarsh prompt fold (~30 prompts, 539/540 rows) is held out entirely; the
18-way classifier is fit on the other official rows plus a decontaminated,
class-capped subset of a supplied pool parquet.  The resulting fold logits are
collected into a (2699, 18) CLASSES-order matrix by ``tmp/412_collect_novelpool.py``
and scored with the canonical k=2 gate.

Two pre-declared runs share this exact script:
``--tag novelmbert --pool novel_pool.parquet`` (82,821+20,548 novel rows) and
``--tag ctrlmbert --pool control_old_pool.parquet`` (seed-42 old-pool subsample
of the same row count).  No hyperparameter is tuned after seeing a result.

Design invariants
-----------------
* Prompt-grouped and fold-held: the held fold's rows never enter fitting or
  any label-derived decision.  Pool text is deduplicated against *all* official
  train text with exp248's ``normalize_text``.
* <=80% VRAM via ``torch.cuda.set_per_process_memory_fraction(0.80)`` installed
  before any allocation; bf16 autocast with fp32 master weights when supported.
* Atomic checkpoints (``*.pt.tmp`` -> ``os.replace``) and atomic OOF/meta writes;
  every fold resumes from its last completed epoch.
* Heavy compute is remote-only: this script raises immediately without CUDA.

Args
----
--fold: utkarsh fold index 0..4 held out.
--data: directory with ``train.csv``, ``folds.npy`` and the pool parquet.
--pool: filename of the pool parquet inside ``--data`` (text/model columns).
--tag: output prefix, e.g. ``novelmbert`` or ``ctrlmbert``.
--out: output directory for OOF npy, checkpoints and JSON meta.
--cap: maximum retained pool rows per class (default 2000, exp248 recipe).
--epochs, --batch, --lr: optimiser settings (defaults 2, 8, 2e-5 = exp333).
--model: HF repo id (default answerdotai/ModernBERT-large).
--max-length: tokenisation length (default 256, exp333 comparability).
--bench / --bench-steps: synthetic speed/VRAM probe, no training.

Return
------
0 on success.  Writes ``<tag>_oof_f<fold>.npy`` and ``<tag>_f<fold>_meta.json``
atomically; stdout carries the meta JSON.

Examples::

    HF_HOME=/tmp/ntl/novelmbert_412/hf USE_HUB_KERNELS=NO \\
      /tmp/ntl/ntl06b/venv/bin/python tmp/412_novelpool_modernbert_oof.py \\
      --fold 0 --data /tmp/ntl/novelmbert_412/data --pool novel_pool.parquet \\
      --tag novelmbert --out /tmp/ntl/novelmbert_412/out/novel

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> train_fold(9, Path('/tmp'), Path('/tmp'), 10, 1, 8, 2e-5, 'x', 'novelmbert')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
import hashlib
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
MODEL = "answerdotai/ModernBERT-large"
VRAM_FRACTION = 0.80


def normalize_text(text: str) -> str:
    """Lowercase / collapse non-alphanumerics, exactly as exp248/exp333.

    Args:
        text: raw passage string.

    Returns:
        Normalized passage used as the exact-duplicate identity.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def sha256_file(path: Path) -> str:
    """Streaming SHA256 of a file, for pool provenance in the meta."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset(train: pd.DataFrame, pool: pd.DataFrame, cap: int = 2000) -> dict[str, Any]:
    """Decontaminate, deduplicate and class-cap the supplied pool (exp248).

    Args:
        train: official train frame with ``text`` / ``model``.
        pool: pool frame with ``text`` / ``model`` (already novel or control).
        cap: maximum pool rows per canonical class.

    Returns:
        Dict with ``text`` (list[str]) and ``y`` (int64 class indices).

    Examples::

        >>> t = pd.DataFrame({'text': ['train a'], 'model': ['gpt-5.5']})
        >>> p = pd.DataFrame({'text': ['train a', 'pool b'], 'model': ['gpt-5.5', 'gpt-5.5']})
        >>> d = build_dataset(t, p, cap=10)
        >>> d['text']
        ['pool b']
        >>> d['y'].tolist()
        [11]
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


def atomic_npy(path: Path, array: np.ndarray) -> None:
    """Atomic ``*.atomic.npy`` -> ``os.replace`` write of an ndarray."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, array)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomic ``*.atomic.json`` -> ``os.replace`` write of a JSON object."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def make_loader(texts: list[str], labels: np.ndarray, tokenizer: Any, batch: int,
                seed: int, max_length: int) -> DataLoader:
    """Tokenize (truncate/pad to ``max_length``) and return a shuffled loader.

    Args:
        texts: passage strings.
        labels: int64 class indices.
        tokenizer: ModernBERT fast tokenizer.
        batch: micro-batch size.
        seed: shuffle seed.
        max_length: fixed sequence length.

    Returns:
        DataLoader of ``(input_ids, attention_mask, labels)``.

    Examples::

        >>> len(make_loader(['a', 'b'], np.array([0, 1]), tok, 2, 0, 256))  # doctest: +SKIP
        1
    """
    enc = tokenizer(texts, truncation=True, max_length=max_length,
                    padding="max_length", return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"],
                       torch.as_tensor(labels, dtype=torch.long))
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=True, generator=gen,
                      num_workers=2, pin_memory=True)


def check_cuda() -> tuple[bool, bool]:
    """Validate CUDA, install the 80% VRAM cap, report bf16 support.

    Returns:
        ``(cuda_ok, bf16_ok)``.

    Examples::

        >>> check_cuda()[1] in (True, False)
        True
    """
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable -- heavy training is forbidden on the local box",
              file=sys.stderr)
        return False, False
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    return True, bool(torch.cuda.is_bf16_supported())


def load_model(model_name: str) -> Any:
    """Load an 18-way ModernBERT classifier in canonical CLASSES column order."""
    labels = {i: c for i, c in enumerate(CLASSES)}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(CLASSES), id2label=labels,
        label2id={v: k for k, v in labels.items()}, torch_dtype=torch.float32,
    )
    return model.cuda()


def benchmark(args: argparse.Namespace) -> int:
    """Synthetic speed/VRAM probe (no training, no artifacts)."""
    cuda_ok, bf16 = check_cuda()
    if not cuda_ok:
        return 2
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model)
    print(f"model loaded in {time.time() - t0:.1f}s bf16={bf16} vocab={len(tok)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    b = args.batch
    ids = torch.randint(0, len(tok), (b, args.max_length)).cuda()
    mask = torch.ones_like(ids)
    lab = torch.randint(0, 18, (b,)).cuda()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.bench_steps):
        t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 2:
            print(f"step {step + 1}: {time.time() - t:.3f}s loss={float(loss):.4f}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"peak_allocated={peak:.2f} GiB ({100 * peak / 24:.1f}% of 24 GiB)", flush=True)
    torch.cuda.empty_cache()
    return 0


def train_fold(fold: int, data_dir: Path, pool_name: str, tag: str, out_dir: Path,
               cap: int, epochs: int, batch: int, lr: float, model_name: str,
               max_length: int = 256) -> dict[str, Any]:
    """Train one fold-held classifier and write atomic OOF logits + meta.

    Args:
        fold: utkarsh fold held out (0..4).
        data_dir: holds ``train.csv``, ``folds.npy`` and the pool parquet.
        pool_name: pool parquet filename inside ``data_dir``.
        tag: output prefix (``novelmbert`` / ``ctrlmbert``).
        out_dir: destination directory.
        cap: per-class pool row cap.
        epochs: training epochs.
        batch: micro-batch size.
        lr: AdamW peak learning rate.
        model_name: HF backbone id.
        max_length: token length.

    Returns:
        Meta dict (fold, accuracy, counts, sha256, peak VRAM, path).

    Examples::

        >>> train_fold(0, Path('/tmp'), 'novel_pool.parquet', 'novelmbert',
        ...     Path('/tmp'), 10, 1, 8, 2e-5, 'm')['fold']  # doctest: +SKIP
        0
    """
    cuda_ok, bf16 = check_cuda()
    if not cuda_ok:
        raise RuntimeError("CUDA unavailable")
    torch.manual_seed(42)
    np.random.seed(42)

    train = pd.read_csv(data_dir / "train.csv")
    pool_path = data_dir / pool_name
    pool = pd.read_parquet(pool_path, columns=["text", "model"])
    folds = np.load(data_dir / "folds.npy")
    y_off = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]

    corpus = build_dataset(train, pool, cap=cap)
    texts = [str(train.iloc[i]["text"]) for i in tr] + corpus["text"]
    labels = np.concatenate([y_off[tr], corpus["y"]]).astype(np.int64)

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dl = make_loader(texts, labels, tok, batch, 42 + fold, max_length)
    model = load_model(model_name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=total
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{tag}_ckpt_f{fold}.pt"
    ckpt_tmp = out_dir / f"{tag}_ckpt_f{fold}.pt.tmp"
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
            ids = ids.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            lab = lab.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += float(loss.detach())
            nb += 1
        print(f"fold{fold} epoch{ep + 1}/{epochs} loss={running / max(nb, 1):.4f} "
              f"elapsed={time.time() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep + 1}, ckpt_tmp)
        os.replace(ckpt_tmp, ckpt)

    model.eval()
    hold = tok([str(train.iloc[i]["text"]) for i in te], truncation=True,
               max_length=max_length, padding="max_length", return_tensors="pt")
    logits = np.zeros((len(te), len(CLASSES)), dtype=np.float32)
    bs = 32
    with torch.no_grad():
        for start in range(0, len(te), bs):
            sl = slice(start, start + bs)
            ids = hold["input_ids"][sl].cuda(non_blocking=True)
            mask = hold["attention_mask"][sl].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                lg = model(input_ids=ids, attention_mask=mask).logits
            logits[sl] = lg.float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise RuntimeError(f"fold{fold}: non-finite logits")
    acc = float((logits.argmax(1) == y_off[te]).mean())
    path = out_dir / f"{tag}_oof_f{fold}.npy"
    atomic_npy(path, logits)

    peak = torch.cuda.max_memory_allocated() / 1024**3
    result = {
        "fold": fold, "signal": tag, "model": model_name,
        "pool": pool_name, "pool_sha256": sha256_file(pool_path),
        "pool_rows_input": int(len(pool)), "pool_rows_used": int(len(corpus["text"])),
        "pool_by_class_used": {c: int(corpus["y"].tolist().count(i))
                               for i, c in enumerate(CLASSES)},
        "accuracy": acc, "rows": int(len(te)), "train_rows": int(len(texts)),
        "cap": int(cap), "epochs": int(epochs), "batch": int(batch), "lr": float(lr),
        "max_length": int(max_length), "bf16": bool(bf16),
        "peak_vram_gib": round(peak, 3), "vram_cap_fraction": VRAM_FRACTION,
        "elapsed_s": round(time.time() - t0, 1), "path": str(path),
    }
    atomic_json(out_dir / f"{tag}_f{fold}_meta.json", result)
    print(json.dumps(result, indent=2), flush=True)
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: benchmark or train one fold; 0 success, 2 bad args/CUDA."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--data", type=Path, default=Path("/tmp/ntl/novelmbert_412/data"))
    p.add_argument("--pool", type=str, default="novel_pool.parquet")
    p.add_argument("--tag", type=str, default="novelmbert")
    p.add_argument("--out", type=Path, default=Path("/tmp/ntl/novelmbert_412/out/novel"))
    p.add_argument("--cap", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--model", type=str, default=MODEL)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-steps", type=int, default=12)
    args = p.parse_args(argv)
    if args.bench:
        return benchmark(args)
    if args.fold not in range(5):
        print("ERROR: --fold must be 0..4", file=sys.stderr)
        return 2
    try:
        print(json.dumps(train_fold(
            args.fold, args.data, args.pool, args.tag, args.out, args.cap,
            args.epochs, args.batch, args.lr, args.model, args.max_length,
        ), indent=2))
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ERROR: fold {args.fold} failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
