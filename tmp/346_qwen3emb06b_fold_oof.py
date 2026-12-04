#!/usr/bin/env python3
"""Fold-held supervised Qwen3-Embedding-0.6B 18-way classifier OOF extractor.

This is a NEW architecture family, deliberately different from the DeBERTa
token-classification family (STATE §43) and the ModernBERT encoder family: the
backbone is the decoder-only Qwen3-0.6B embedding model, and the decision head
is a mean-pooled sequence representation followed by LayerNorm + a single
linear 18-way classifier.  All 0.6B backbone parameters are fine-tuned (no
frozen embeddings, no LoRA).  Each utkarsh fold is held out entirely (all of
its prompts); the model is trained on the 2160 remaining official rows plus a
decontaminated, class-capped subset of the 226k open pool, mirroring the
provenance recipe of ``tmp/248_deberta_pool_oof.py``.

The resulting (2699, 18) logit matrix in CLASSES order is a genuine candidate
signal for the canonical k=2 gate and the mandatory F1/F2/F3 guard.

All writes are atomic (``*.tmp`` -> ``os.replace``), including per-epoch
optimizer checkpoints, per-fold logits and per-fold metadata, so a interrupted
run can be resumed without recomputing earlier epochs.  Compute is intended
for an xssh campus GPU host only; the local workstation is orchestration-only.

Usage on a campus GPU host::

    /tmp/ntl/ntl06b/venv/bin/python /tmp/ntl/ntl06b/scripts/train_qwen3emb06b.py \
        --fold 0 --data /tmp/ntl/ntl06b/data --model /tmp/ntl/ntl06b/model \
        --out /tmp/ntl/ntl06b/out

Examples (API)::

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> build_dataset(train, pool, cap=10)['pool_y'].shape
    (180,)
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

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

SEED = 42
VRAM_CAP = 0.80  # never allocate more than 80% of the visible GPU memory


def normalize_text(text: str) -> str:
    """Normalize a passage for exact-duplicate decontamination.

    Copied verbatim from ``tmp/248_deberta_pool_oof.py`` so this backbone uses
    exactly the same decontamination semantics as the DeBERTa comparison.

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

    Copied verbatim from ``tmp/248_deberta_pool_oof.py``.  Pool rows whose
    normalized text matches ANY official train passage (including the held-out
    fold) are removed, as are duplicate pool rows.  The remainder is capped at
    ``cap`` rows per class so the 18 balanced-accuracy categories stay balanced.

    Args:
        train: official train DataFrame with ``text`` and ``model`` columns.
        pool: open-pool DataFrame with ``text`` and ``model`` columns.
        cap: maximum pool passages retained per model class.

    Returns:
        Dict with ``pool_text`` (list[str]), ``pool_y`` (int ndarray) and
        ``n_dropped`` (int) for the pooled training rows.

    Examples::

        >>> d = build_dataset(train, pool, cap=10)
        >>> len(d['pool_text']) == len(d['pool_y'])
        True
        >>> set(np.unique(d['pool_y'])).issubset(set(range(18)))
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
    return {"pool_text": texts, "pool_y": ys, "n_dropped": len(pool) - len(texts)}


class MeanPoolClassifier(nn.Module):
    """Decoder-backbone + masked mean pooling + LayerNorm + 18-way linear head.

    Unlike DeBERTa's CLS token classifier, the sequence representation is the
    attention-mask-weighted mean over all non-padding token hidden states —
    the native readout of an embedding model — followed by a learned head.

    Args:
        backbone: a HF Qwen3Model (base, no causal LM head).
        hidden: backbone hidden size (1024 for Qwen3-Embedding-0.6B).
        n_classes: number of output classes (18).

    Examples::

        >>> m = MeanPoolClassifier(nn.Module(), 4, 3)  # doctest: +SKIP
        >>> m is not None
        True
    """

    def __init__(self, backbone: nn.Module, hidden: int, n_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Compute 18-way logits for a padded token batch.

        Args:
            input_ids: (batch, seq) integer token ids.
            attention_mask: (batch, seq) 1 for real tokens, 0 for padding.

        Returns:
            Float tensor of shape (batch, n_classes) with unnormalized logits.

        Examples::

            >>> m = MeanPoolClassifier(nn.Module(), 4, 3)  # doctest: +SKIP
            >>> m(torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4)).shape  # doctest: +SKIP
            torch.Size([1, 3])
        """
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(self.norm(pooled.to(torch.float32)))


def atomic_save_npy(path: Path, arr: np.ndarray) -> Path:
    """Write a NumPy array atomically via a sibling ``.tmp`` file.

    Args:
        path: final destination path.
        arr: array to serialize.

    Returns:
        The final path after ``os.replace``.

    Examples::

        >>> atomic_save_npy(Path('/tmp/x.npy'), np.zeros(2)).name
        'x.npy'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)
    return path


def atomic_write_json(path: Path, obj: dict[str, Any]) -> Path:
    """Write a JSON object atomically via a sibling ``.tmp`` file.

    Args:
        path: final destination path.
        obj: JSON-serializable dictionary.

    Returns:
        The final path after ``os.replace``.

    Examples::

        >>> atomic_write_json(Path('/tmp/x.json'), {'a': 1}).name
        'x.json'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def atomic_save_pt(path: Path, payload: dict[str, Any]) -> Path:
    """Write a torch checkpoint atomically via a sibling ``.tmp`` file.

    Args:
        path: final destination path.
        payload: state dict / scheduler / epoch container.

    Returns:
        The final path after ``os.replace``.

    Examples::

        >>> atomic_save_pt(Path('/tmp/x.pt'), {'epoch': 1}).name  # doctest: +SKIP
        'x.pt'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def tokenize(texts: list[str], tok: Any, max_length: int) -> dict[str, torch.Tensor]:
    """Tokenize passages into fixed-length padded tensors.

    Args:
        texts: input passages.
        tok: HF fast tokenizer for the local Qwen3-Embedding model.
        max_length: truncation / padding length (256 per the brief).

    Returns:
        Dict with ``input_ids`` and ``attention_mask`` long tensors.

    Examples::

        >>> # tokenize(['a short passage'], tok, 256)['input_ids'].shape  # doctest: +SKIP
        torch.Size([1, 256])
    """
    return tok(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )


def predict(
    model: MeanPoolClassifier,
    texts: list[str],
    tok: Any,
    max_length: int,
    batch: int,
    amp_dtype: torch.dtype,
    amp_enabled: bool = True,
) -> np.ndarray:
    """Run fold-held inference and return float32 logits in CLASSES order.

    Args:
        model: trained classifier in eval mode (moved to GPU by caller).
        texts: held-out passages, one per row.
        tok: HF tokenizer.
        max_length: tokenization length.
        batch: inference micro-batch size.
        amp_dtype: autocast dtype (bfloat16/float16) used in training.
        amp_enabled: False for pure fp32 inference (no bf16 GEMMs).

    Returns:
        Array of shape (len(texts), 18) with float32 logits.

    Examples::

        >>> predict(model, ['hello'], tok, 256, 32, torch.bfloat16).shape  # doctest: +SKIP
        (1, 18)
    """
    enc = tokenize(texts, tok, max_length)
    n = len(texts)
    out = np.zeros((n, len(CLASSES)), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch):
            sl = slice(start, min(start + batch, n))
            ids = enc["input_ids"][sl].cuda(non_blocking=True)
            mask = enc["attention_mask"][sl].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(ids, mask)
            out[sl] = logits.float().cpu().numpy()
    return out


def train_fold(
    fold: int,
    data_dir: Path,
    model_dir: Path,
    out_dir: Path,
    cap: int,
    epochs: int,
    batch: int,
    lr: float,
    max_length: int,
    amp: str,
    max_train_rows: int,
    attn: str = "eager",
    pin_memory: bool = False,
    log_every: int = 250,
    nan_guard: bool = False,
) -> dict[str, Any]:
    """Train one fold-held Qwen3-Embedding classifier and save atomic logits.

    Args:
        fold: utkarsh fold index (0-4) held out from training.
        data_dir: directory holding ``train.csv``, ``ntl_open_pool.parquet``
            and ``folds.npy``.
        model_dir: local directory containing the Qwen3-Embedding-0.6B weights
            and tokenizer.
        out_dir: destination for ``qwen3emb06b_oof_f{fold}.npy``, per-epoch
            checkpoints and fold metadata.
        cap: per-class open-pool row cap passed to ``build_dataset``.
        epochs: number of fine-tuning epochs over the pooled corpus.
        batch: per-device micro-batch size.
        lr: AdamW peak learning rate.
        max_length: tokenization length (256).
        amp: ``bfloat16`` or ``float16`` autocast choice.
        max_train_rows: if >0, cap total training rows (smoke-test only).
        attn: HF attention implementation (``eager`` is the conservative
            default after a batch-16 SDPA CUDA illegal-address crash).
        pin_memory: whether to pin host tensors; disabled by default to avoid
            asynchronous pinned-buffer frees on CUDA 13 / torch 2.15.
        log_every: loss logging frequency (diagnostics use 10).
        nan_guard: if True, skip a non-finite batch instead of updating weights
            and record it in the fold metadata (never impute logits).

    Returns:
        Dict with fold index, held-out argmax accuracy, row counts, checkpoint
        epoch and output path.  Logits are written atomically (``*.tmp`` ->
        replace), never partially.

    Examples::

        >>> train_fold(0, Path('/tmp/ntl/data'), Path('/tmp/ntl/model'),
        ...            Path('/tmp/ntl/out'), 2000, 2, 16, 2e-5, 256,
        ...            'bfloat16', 0)['fold']  # doctest: +SKIP
        0
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    amp_dtype = torch.bfloat16 if amp == "bfloat16" else torch.float16
    amp_enabled = amp != "fp32"  # fp32 avoids bf16 cuBLASGEMM (Xid 13 on CUDA 13.2/RTX3090)
    t0 = time.time()
    train = pd.read_csv(data_dir / "train.csv")
    pool = pd.read_parquet(data_dir / "ntl_open_pool.parquet")
    folds = np.load(data_dir / "folds.npy")
    y_off = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]

    corpus = build_dataset(train, pool, cap=cap)
    texts = [str(train.iloc[i]["text"]) for i in tr] + corpus["pool_text"]
    labels = np.concatenate([y_off[tr], corpus["pool_y"]]).astype(np.int64)
    if max_train_rows > 0 and len(texts) > max_train_rows:
        rng = np.random.default_rng(SEED)
        take = np.sort(rng.choice(len(texts), size=max_train_rows, replace=False))
        texts = [texts[i] for i in take]
        labels = labels[take]

    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tokenize(texts, tok, max_length)
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, pin_memory=pin_memory)

    backbone = AutoModel.from_pretrained(
        str(model_dir), torch_dtype=torch.float32, attn_implementation=attn
    )
    hidden = int(backbone.config.hidden_size)
    model = MeanPoolClassifier(backbone, hidden, len(CLASSES)).cuda()
    # Hard VRAM guard: PyTorch raises CUDA OOM before exceeding this fraction.
    torch.cuda.set_per_process_memory_fraction(VRAM_CAP)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, min(100, total // 10)))
        * 0.5
        * (1.0 + np.cos(np.pi * s / max(1, total))),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"qwen3emb06b_ckpt_f{fold}.pt"
    logits_path = out_dir / f"qwen3emb06b_oof_f{fold}.npy"
    start_ep = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_ep = int(state["epoch"])
        print(f"fold{fold} resumed from epoch {start_ep}", flush=True)
    if start_ep >= epochs and logits_path.exists():
        logits = np.load(logits_path)
        acc = float((logits.argmax(1) == y_off[te]).mean())
        return {
            "fold": fold,
            "accuracy": acc,
            "rows": int(len(te)),
            "train_rows": int(len(texts)),
            "pool_rows": int(corpus["n_dropped"] >= 0 and len(corpus["pool_text"])),
            "pool_dropped_vs_official_or_dup": int(corpus["n_dropped"]),
            "epoch_done": start_ep,
            "resumed": True,
            "elapsed_s": round(time.time() - t0, 1),
            "path": str(logits_path),
        }

    n_nan = 0
    for ep in range(start_ep, epochs):
        model.train()
        last_loss = float("nan")
        for step, (ids, mask, lab) in enumerate(dl):
            ids = ids.cuda(non_blocking=pin_memory)
            mask = mask.cuda(non_blocking=pin_memory)
            lab = lab.cuda(non_blocking=pin_memory)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(ids, mask)
                loss = nn.functional.cross_entropy(logits.float(), lab)
            if nan_guard and not np.isfinite(last_loss := float(loss.detach())):
                n_nan += 1
                print(f"fold{fold} ep{ep + 1} step{step + 1} NON-FINITE LOSS skipped", flush=True)
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.detach())
            if (step + 1) % log_every == 0:
                print(
                    f"fold{fold} ep{ep + 1}/{epochs} step{step + 1}/{len(dl)} "
                    f"loss={last_loss:.4f} vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
                    f"elapsed={time.time() - t0:.0f}s",
                    flush=True,
                )
        print(
            f"fold{fold} epoch{ep + 1}/{epochs} done loss={last_loss:.4f} "
            f"vram_peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
            f"elapsed={time.time() - t0:.0f}s",
            flush=True,
        )
        atomic_save_pt(
            ckpt,
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep + 1,
            },
        )

    logits = predict(
        model, [str(train.iloc[i]["text"]) for i in te], tok, max_length, 32, amp_dtype, amp_enabled
    )
    atomic_save_npy(logits_path, logits)
    acc = float((logits.argmax(1) == y_off[te]).mean())
    result = {
        "fold": fold,
        "accuracy": acc,
        "rows": int(len(te)),
        "train_rows": int(len(texts)),
        "pool_rows": int(len(corpus["pool_text"])),
        "pool_dropped_vs_official_or_dup": int(corpus["n_dropped"]),
        "epoch_done": epochs,
        "resumed": start_ep > 0,
        "nan_batches_skipped": n_nan,
        "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "path": str(logits_path),
    }
    atomic_write_json(out_dir / f"qwen3emb06b_f{fold}_meta.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def assemble_oof(data_dir: Path, out_dir: Path, dest: Path) -> dict[str, Any]:
    """Assemble the five fold logit files into a full (2699, 18) OOF matrix.

    Args:
        data_dir: directory holding ``folds.npy`` and ``train.csv``.
        out_dir: directory holding the five ``qwen3emb06b_oof_f{fold}.npy``.
        dest: final full-matrix destination (atomically written).

    Returns:
        Dict with shape, per-fold row counts, overall argmax accuracy and
        destination path.  Raises ``RuntimeError`` on any missing fold file or
        row-count mismatch (no imputation, honest partial failures).

    Examples::

        >>> assemble_oof(Path('/tmp/data'), Path('/tmp/out'), Path('/tmp/oof.npy'))  # doctest: +SKIP
        {'shape': [2699, 18], ...}
    """
    folds = np.load(data_dir / "folds.npy")
    train = pd.read_csv(data_dir / "train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    full = np.full((len(train), len(CLASSES)), np.nan, dtype=np.float32)
    rows: dict[str, int] = {}
    for f in range(5):
        p = out_dir / f"qwen3emb06b_oof_f{f}.npy"
        if not p.exists():
            raise RuntimeError(f"missing fold logits {p} — refusing to impute")
        lg = np.load(p)
        idx = np.where(folds == f)[0]
        if lg.shape != (len(idx), len(CLASSES)):
            raise RuntimeError(f"fold {f}: shape {lg.shape} != {(len(idx), len(CLASSES))}")
        full[idx] = lg
        rows[str(f)] = int(len(idx))
    if not np.isfinite(full).all():
        raise RuntimeError("OOF matrix has NaN/Inf rows — refusing to impute")
    atomic_save_npy(dest, full)
    return {
        "shape": list(full.shape),
        "rows_per_fold": rows,
        "argmax_accuracy": round(float((full.argmax(1) == y).mean()), 6),
        "path": str(dest),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: train one fold (or assemble all five) with atomic checkpoints.

    Args:
        argv: optional argument list (defaults to ``sys.argv[1:]``).  Use
            ``--fold 0..4`` to train a fold or ``--fold -1`` to assemble.

    Returns:
        0 on success; 2 when CUDA is unavailable or arguments are invalid.

    Examples::

        >>> main(['--fold', '9'])  # doctest: +SKIP
        2
        >>> main(['--fold', '-1'])  # doctest: +SKIP
        0
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, required=True, help="0..4 train; -1 assemble OOF")
    parser.add_argument("--data", type=Path, default=Path("/tmp/ntl/ntl06b/data"))
    parser.add_argument("--model", type=Path, default=Path("/tmp/ntl/ntl06b/model"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/ntl/ntl06b/out"))
    parser.add_argument("--dest", type=Path, default=Path("/tmp/ntl/ntl06b/out/qwen3emb06b_oof.npy"))
    parser.add_argument("--cap", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--amp", choices=("bfloat16", "float16", "fp32"), default="bfloat16")
    parser.add_argument("--max-train-rows", type=int, default=0, help="smoke-test row cap")
    parser.add_argument("--attn", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--pin-memory", action="store_true", help="re-enable pinned host copies")
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--nan-guard", action="store_true", help="skip non-finite batches")
    args = parser.parse_args(argv)
    if args.fold < -1 or args.fold > 4:
        print("ERROR: --fold must be 0..4 or -1 (assemble)", file=sys.stderr)
        return 2
    if args.fold >= 0 and not torch.cuda.is_available():
        print("ERROR: CUDA unavailable", file=sys.stderr)
        return 2
    if args.fold >= 0:
        print(json.dumps(
            train_fold(args.fold, args.data, args.model, args.out, args.cap, args.epochs,
                       args.batch, args.lr, args.max_length, args.amp, args.max_train_rows,
                       args.attn, args.pin_memory, args.log_every, args.nan_guard),
            indent=2,
        ))
    else:
        print(json.dumps(assemble_oof(args.data, args.out, args.dest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
