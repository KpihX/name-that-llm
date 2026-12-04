#!/usr/bin/env python3
"""Fold-0 max_length=512 probe for ModernBERT-large (exp350 / ml512).

Identical recipe to ``tmp/333_modernbert_large_pool_oof.py`` except that the
tokeniser cap is 512 (not 256), the micro-batch is 4 (not 8), and only ONE
fold (fold 0) is trained for ONE epoch. A pre-declared truncation audit counts
the fraction of official passages exceeding 256 and 512 tokens with the exact
model tokeniser BEFORE any fitting starts. Artifacts use the ``ml512_`` prefix
so they never overwrite the exp333 decontaminated-256 fold files.

This is the ModernBERT-large counterpart of ``tmp/248_deberta_pool_oof.py``.
One utkarsh prompt fold (all ~30 of its prompts) is held out entirely; the
classifier is fit on the 2160 remaining official rows plus a decontaminated,
class-capped subset of the 226k open pool (<=2000 rows per class). The resulting
per-fold logits are scattered into a (2699, 18) CLASSES-order matrix on the
local orchestration box and fed to the canonical k=2 gate and F1/F2/F3 guard.

Design invariants
-----------------
* **Prompt-grouped, fold-held**: the held fold's rows are never used for
  fitting, tokenisation statistics, or label-derived decisions. Only the four
  other folds' official rows and the decontaminated pool are training data.
* **No leakage from the eval proxy**: the pool is deduplicated against *all*
  official train text (including the held fold) with the same ``normalize_text``
  used by exp248, so no eval passage reappears in the training corpus.
* **<=80% VRAM**: ``torch.cuda.set_per_process_memory_fraction(0.80)`` is
  installed before any allocation. Peak VRAM is recorded in the fold meta.
* **bf16 if supported**: fp32 master weights with a bf16 forward/backward
  autocast (``torch.autocast('cuda', dtype=bfloat16)``). Falls back to full fp32
  on hardware without bf16.
* **Atomic checkpoints**: every epoch writes ``*.pt.tmp`` then ``os.replace``;
  the fold logits and JSON meta use the same ``*.tmp -> replace`` pattern so a
  crash mid-write can never leave a partial artifact that looks complete.
* **Resumable**: if a checkpoint exists, the fold resumes at the saved epoch.

Usage on a campus GPU host (scratch only under /tmp/ntl/)::

    HF_HOME=/tmp/ntl/hf /tmp/ntl/venv/bin/python tmp/333_modernbert_large_pool_oof.py \
        --fold 0 --data /tmp/ntl/data --out /tmp/ntl/ml512/out --max-length 512 --batch 4 --epochs 1

Quick speed/VRAM benchmark (no training, exits after --bench-steps steps)::

    HF_HOME=/tmp/ntl/hf /tmp/ntl/venv/bin/python tmp/333_modernbert_large_pool_oof.py \
        --bench --bench-steps 12 --batch 16

Examples (API)::

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> build_dataset(train, pool, cap=10)['y'].shape[0] == len(build_dataset(train, pool, cap=10)['text'])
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

# Canonical column order, shared verbatim with scripts/canonical_gate.py.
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
VRAM_FRACTION = 0.80  # hard cap: never allocate more than 80% of the visible card


def normalize_text(text: str) -> str:
    """Normalize a passage for exact-duplicate decontamination.

    Mirrors ``tmp/248_deberta_pool_oof.py`` exactly: lowercase, collapse every
    run of non-alphanumeric characters to one space, strip edge whitespace.
    Two passages with the same normalized form are considered duplicates.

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
    """Build a decontaminated, class-balanced pool corpus (exp248 recipe).

    Pool rows whose normalized text matches *any* official train passage are
    dropped, as are duplicate pool rows (first occurrence wins). The remainder
    is capped at ``cap`` rows per model class so the 18 balanced-accuracy
    categories stay balanced. Rows are ordered by ``CLASSES`` then by pool order.

    Args:
        train: official train DataFrame with ``text`` and ``model`` columns.
        pool: open-pool DataFrame with ``text`` and ``model`` columns.
        cap: maximum pool passages retained per model class.

    Returns:
        Dict with ``text`` (list[str]) and ``y`` (int64 ndarray of class indices)
        for the retained pool training rows.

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


def atomic_npy(path: Path, array: np.ndarray) -> None:
    """Write a numpy array atomically via ``*.atomic.npy`` then ``os.replace``.

    Args:
        path: final destination ``.npy`` path; its parent must exist.
        array: finite ndarray to serialise.

    Examples::

        >>> atomic_npy(Path('/tmp/x.npy'), np.zeros((2, 18)))
        >>> np.load('/tmp/x.npy').shape
        (2, 18)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, array)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a JSON object atomically via ``*.atomic.json`` then ``os.replace``.

    Args:
        path: final destination ``.json`` path; its parent must exist.
        obj: JSON-serialisable dict.

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'a': 1})
        >>> json.loads(Path('/tmp/x.json').read_text())['a']
        1
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def make_loader(
    texts: list[str], labels: np.ndarray, tokenizer: Any, batch: int, seed: int, max_length: int = 256
) -> DataLoader:
    """Tokenize a corpus and return a shuffled DataLoader.

    ``max_length`` and right padding are fixed for all splits, matching exp248
    when 256 is used so the ModernBERT result stays directly comparable.

    Args:
        texts: passage strings.
        labels: int64 class-index array of the same length.
        tokenizer: a ``PreTrainedTokenizerFast`` for the ModernBERT model.
        batch: micro-batch size.
        seed: shuffle seed (per fold for reproducibility).
        max_length: tokeniser truncation/padding cap (256 or 512 here).

    Returns:
        A ``DataLoader`` yielding ``(input_ids, attention_mask, labels)``.

    Examples::

        >>> len(make_loader(['a', 'b'], np.array([0, 1]), tok, 2, 0))
        1
    """
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.as_tensor(labels, dtype=torch.long))
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=True, generator=gen, num_workers=2, pin_memory=True)


def truncation_audit(texts: list[str], tokenizer: Any) -> dict[str, Any]:
    """Pre-declared audit: untruncated token lengths of the official passages.

    Uses the exact ModernBERT tokeniser with special tokens included, so the
    reported counts are the lengths the model actually sees. Runs BEFORE any
    fitting and is written atomically to the fold meta / a standalone JSON.

    Args:
        texts: the 2699 official ``train.csv`` passage strings.
        tokenizer: model tokeniser (``add_special_tokens=True`` by default).

    Returns:
        Dict with n, mean/max/p95 length and fractions strictly above 256
        (the exp333 cap) and 512 (this experiment's cap).

    Examples::

        >>> a = truncation_audit(['hello world'], tok)  # doctest: +SKIP
        >>> a['n']
        1
    """
    enc = tokenizer(list(texts), truncation=False, padding=False, return_length=True)
    lengths = np.asarray(enc["length"], dtype=np.int64)
    n = int(len(lengths))
    return {
        "n": n,
        "mean_len": round(float(lengths.mean()), 3),
        "p50_len": int(np.percentile(lengths, 50)),
        "p95_len": int(np.percentile(lengths, 95)),
        "p99_len": int(np.percentile(lengths, 99)),
        "max_len": int(lengths.max()),
        "n_gt_256": int((lengths > 256).sum()),
        "frac_gt_256": round(float((lengths > 256).mean()), 6),
        "n_gt_512": int((lengths > 512).sum()),
        "frac_gt_512": round(float((lengths > 512).mean()), 6),
    }


def check_cuda() -> tuple[bool, bool]:
    """Validate CUDA availability and install the <=80% VRAM cap.

    Returns:
        ``(cuda_ok, bf16_ok)`` where ``bf16_ok`` is True when the device
        supports bfloat16 autocast.

    Examples::

        >>> check_cuda()[0]  # doctest: +SKIP
        True
    """
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable -- heavy training is forbidden on the local box", file=sys.stderr)
        return False, False
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    bf16 = bool(torch.cuda.is_bf16_supported())
    return True, bf16


def load_model(model_name: str, bf16: bool) -> Any:
    """Load an 18-way ModernBERT classifier in CLASSES column order.

    Weights stay in fp32 (master copy for AdamW) while the forward pass is
    autocast to bf16 when supported. ``id2label`` is pinned to ``CLASSES`` so
    output column ``i`` is unambiguously class ``CLASSES[i]``.

    Args:
        model_name: HF repo id (default ``answerdotai/ModernBERT-large``).
        bf16: whether the device supports bfloat16 autocast.

    Returns:
        The model moved to CUDA.

    Examples::

        >>> m = load_model(MODEL, True)  # doctest: +SKIP
        >>> m.config.num_labels
        18
    """
    labels = {i: c for i, c in enumerate(CLASSES)}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(CLASSES),
        id2label=labels,
        label2id={v: k for k, v in labels.items()},
        torch_dtype=torch.float32,
    )
    return model.cuda()


def benchmark(args: argparse.Namespace) -> int:
    """Time a handful of synthetic train steps and report peak VRAM.

    Args:
        args: parsed CLI namespace; ``--bench-steps`` and ``--batch`` are used.

    Returns:
        0 on success, 2 when CUDA is missing.

    Examples::

        >>> benchmark(argparse.Namespace(batch=8, bench_steps=2))
        0
    """
    cuda_ok, bf16 = check_cuda()
    if not cuda_ok:
        return 2
    use_bf16 = bf16 and getattr(args, "amp", "bf16") == "bf16"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, use_bf16)
    print(
        f"model loaded in {time.time() - t0:.1f}s bf16={bf16} vocab={len(tok)}",
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    b = args.batch
    L = getattr(args, "max_length", 256)
    ids = torch.randint(0, len(tok), (b, L)).cuda()
    mask = torch.ones_like(ids)
    lab = torch.randint(0, 18, (b,)).cuda()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.bench_steps):
        t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step >= 2:  # skip warmup
            print(f"step {step + 1}: {time.time() - t:.3f}s loss={float(loss):.4f}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"peak_allocated={peak:.2f} GiB / 24 GiB ({100 * peak / 24:.1f}%)", flush=True)
    torch.cuda.empty_cache()
    return 0


def train_fold(
    fold: int,
    data_dir: Path,
    out_dir: Path,
    cap: int,
    epochs: int,
    batch: int,
    lr: float,
    model_name: str,
    max_length: int = 512,
    amp: str = "bf16",
) -> dict[str, Any]:
    """Train one fold-held ModernBERT-large model and save atomic OOF logits.

    The model is fit on the union of (a) the 2160 official rows outside ``fold``
    and (b) the decontaminated class-capped pool. Evaluation logits are produced
    for the ``np.where(folds == fold)[0]`` rows in that exact order. Per-epoch
    checkpoints allow a crashed run to resume without recomputing earlier epochs.

    Args:
        fold: utkarsh fold index (0-4) held out from training.
        data_dir: directory with ``train.csv``, ``ntl_open_pool.parquet``,
            ``folds.npy``.
        out_dir: destination for ``ml512_oof_f{fold}.npy``, the per-epoch
            ``ml512_ckpt_f{fold}.pt`` and fold JSON meta.
        cap: per-class pool row cap passed to ``build_dataset``.
        epochs: number of training epochs over the pooled corpus.
        batch: per-device micro-batch size.
        lr: AdamW peak learning rate.
        model_name: HF repo id for the ModernBERT backbone.
        max_length: tokeniser cap (512 here; exp333 used 256).
        amp: "bf16" (exp333 recipe) or "fp32" (bf16 autocast NaNs at length 512).

    Returns:
        Dict with fold index, held-out argmax accuracy, row counts, peak VRAM,
        elapsed seconds and output path. All artifacts are written atomically.

    Examples::

        >>> train_fold(0, Path('/tmp/ntl/data'), Path('/tmp/ntl/out'), 2000, 2, 8, 2e-5, MODEL)['fold']
        0
    """
    cuda_ok, bf16 = check_cuda()
    if not cuda_ok:
        raise RuntimeError("CUDA unavailable")
    use_bf16 = bf16 and amp == "bf16"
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

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # PRE-DECLARED AUDIT — measured before any fitting; no labels involved.
    audit = truncation_audit([str(t) for t in train["text"]], tok)
    audit["model"] = model_name
    audit["fold"] = fold
    audit["cap_used"] = max_length
    print(f"TRUNCATION_AUDIT {json.dumps(audit)}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / f"ml512_truncation_audit_f{fold}.json", audit)

    dl = make_loader(texts, labels, tok, batch, seed=42 + fold, max_length=max_length)
    model = load_model(model_name, use_bf16)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=total
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"ml512_ckpt_f{fold}.pt"
    ckpt_tmp = out_dir / f"ml512_ckpt_f{fold}.pt.tmp"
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
        running = 0.0
        nb = 0
        for ids, mask, lab in dl:
            ids = ids.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            lab = lab.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += float(loss.detach())
            nb += 1
        print(
            f"fold{fold} epoch{ep + 1}/{epochs} loss={running / max(nb, 1):.4f} "
            f"elapsed={time.time() - t0:.0f}s",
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
        max_length=max_length,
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
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg = model(input_ids=ids, attention_mask=mask).logits
            logits[sl] = lg.float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise RuntimeError(f"fold{fold}: non-finite logits")
    acc = float((logits.argmax(1) == y_off[te]).mean())
    path = out_dir / f"ml512_oof_f{fold}.npy"
    atomic_npy(path, logits)

    peak = torch.cuda.max_memory_allocated() / 1024**3
    result = {
        "fold": fold,
        "signal": "ml512_modernbert_large",
        "model": model_name,
        "max_length": int(max_length),
        "truncation_audit": audit,
        "accuracy": acc,
        "rows": int(len(te)),
        "train_rows": int(len(texts)),
        "pool_rows": int(len(corpus["text"])),
        "cap": int(cap),
        "epochs": int(epochs),
        "batch": int(batch),
        "lr": float(lr),
        "bf16": bool(use_bf16),
        "amp": amp,
        "peak_vram_gib": round(peak, 3),
        "vram_cap_fraction": VRAM_FRACTION,
        "elapsed_s": round(time.time() - t0, 1),
        "path": str(path),
    }
    atomic_json(out_dir / f"ml512_f{fold}_meta.json", result)
    print(json.dumps(result, indent=2), flush=True)
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: benchmark or train one fold and write its OOF logits atomically.

    Args:
        argv: optional argument list (defaults to ``sys.argv[1:]``) supporting
            ``--fold``, ``--data``, ``--out``, ``--cap``, ``--epochs``,
            ``--batch``, ``--lr``, ``--model`` and ``--bench``/``--bench-steps``.

    Returns:
        0 on success; 2 when CUDA is unavailable or inputs are invalid.

    Examples::

        >>> main(['--fold', '9'])
        2
        >>> main(['--help'])
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--data", type=Path, default=Path("/tmp/ntl/data"))
    p.add_argument("--out", type=Path, default=Path("/tmp/ntl/ml512/out"))
    p.add_argument("--cap", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--model", type=str, default=MODEL)
    p.add_argument("--max-length", type=int, default=512, help="tokeniser cap (exp333 used 256)")
    p.add_argument("--amp", choices=("bf16", "fp32"), default="bf16", help="autocast mode")
    p.add_argument("--bench", action="store_true", help="run a synthetic speed/VRAM benchmark")
    p.add_argument("--bench-steps", type=int, default=12)
    args = p.parse_args(argv)
    if args.bench:
        return benchmark(args)
    if args.fold not in range(5):
        print("ERROR: --fold must be 0..4", file=sys.stderr)
        return 2
    try:
        print(
            json.dumps(
                train_fold(
                    args.fold, args.data, args.out, args.cap, args.epochs,
                    args.batch, args.lr, args.model, args.max_length, args.amp,
                ),
                indent=2,
            )
        )
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ERROR: fold {args.fold} failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
