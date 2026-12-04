#!/usr/bin/env python3
"""Novel-pool full-finetune Qwen3-Embedding-0.6B fold-held (2699,18) OOF extractor.

PURPOSE
-------
Decisive new-data test for the strongest historically-correlated encoder family.
``tmp/346_qwen3emb06b_fold_oof.py`` full-finetuned Qwen3-Embedding-0.6B on the
OLD open pool and was F3-negative. This script keeps the exact same backbone,
head, hyperparameters and utkarsh prompt-disjoint folds, but replaces the pool
with the 103,369 genuinely NOVEL passages staged locally by the orchestrator:

  * ``ntl_stage1_pool_union.parquet`` rows whose ``pool_origin`` is one of
    ``openai_codex_gen`` (35,132), ``claude_code_gen`` (25,105) or
    ``nlm_pool_v5`` (22,584) -> 82,821 rows;
  * ``ntl_newauth_cg.csv`` -> 20,548 novel Claude/Gemini rows.

Both sources have ZERO exact/normalized overlap with the 2699 official rows and
with each other (verified locally at staging time and re-asserted here). For
each fold the 540/539 official rows of that fold are excluded from training;
the novel pool is never an eval-row source. Training uses a deterministic
per-class cap (default 2000) so the 18 balanced-accuracy classes stay balanced.

All writes are atomic (``*.tmp`` -> ``os.replace``): per-epoch optimizer
checkpoints, per-fold logits, per-fold metadata and the assembled OOF, so an
interrupted run resumes without recomputing earlier epochs. Compute belongs on
an xssh campus GPU host under ``/tmp/ntl/novelqwen/``; the local workstation is
orchestration-only.

USAGE (on barbue, remote venv + staged data/model)::

    /tmp/ntl/novelqwen/venv/bin/python /tmp/ntl/novelqwen/scripts/413_novelpool_qwen3emb06b_oof.py \
        --verify-only --data /tmp/ntl/novelqwen/data
    /tmp/ntl/novelqwen/venv/bin/python /tmp/ntl/novelqwen/scripts/413_novelpool_qwen3emb06b_oof.py \
        --fold 0 --data /tmp/ntl/novelqwen/data --model /tmp/ntl/novelqwen/model \
        --out /tmp/ntl/novelqwen/out --cap 2000 --epochs 2 --batch 8 --lr 2e-5 \
        --max-length 256 --amp bfloat16 --attn eager
    /tmp/ntl/novelqwen/venv/bin/python /tmp/ntl/novelqwen/scripts/413_novelpool_qwen3emb06b_oof.py \
        --fold -1 --data /tmp/ntl/novelqwen/data --out /tmp/ntl/novelqwen/out \
        --dest /tmp/ntl/novelqwen/out/novelpool_qwen3emb_oof.npy

EXAMPLES (API)::

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> NOVEL_ORIGINS == {'openai_codex_gen', 'claude_code_gen', 'nlm_pool_v5'}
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
import pyarrow.parquet as pq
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
VRAM_CAP = 0.72  # hard cap 17.3 GiB of the 24 GiB card (< 18 GiB compliance target)
NOVEL_ORIGINS = {"openai_codex_gen", "claude_code_gen", "nlm_pool_v5"}


def normalize_text(text: str) -> str:
    """Normalize a passage for exact-duplicate decontamination.

    Copied verbatim from ``tmp/248_deberta_pool_oof.py`` / ``tmp/346`` so the
    decontamination semantics match every earlier encoder comparison.

    Args:
        text: raw passage string from train.csv or a novel pool source.

    Returns:
        Lowercase alphanumeric-token string with collapsed whitespace.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def atomic_save_npy(path: Path, arr: np.ndarray) -> Path:
    """Write a NumPy array atomically via a sibling ``.tmp`` file.

    Args:
        path: final destination path.
        arr: array to serialize.

    Returns:
        The final path after ``os.replace``.

    Examples::

        >>> atomic_save_npy(Path('/tmp/x.npy'), np.zeros(2)).name  # doctest: +SKIP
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

        >>> atomic_write_json(Path('/tmp/x.json'), {'a': 1}).name  # doctest: +SKIP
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


def load_official(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load official train.csv, utkarsh folds and CLASSES-ordered labels.

    Args:
        data_dir: directory holding ``train.csv`` and ``folds.npy``.

    Returns:
        Tuple ``(train, folds, y_off)`` with folds of shape (2699,) and values
        0..4, and y_off of shape (2699,) in CLASSES index order.

    Examples::

        >>> train, folds, y = load_official(Path('/tmp/ntl/novelqwen/data'))  # doctest: +SKIP
        >>> folds.shape, y.shape  # doctest: +SKIP
        ((2699,), (2699,))
    """
    train = pd.read_csv(data_dir / "train.csv")
    folds = np.load(data_dir / "folds.npy")
    if len(folds) != len(train):
        raise RuntimeError(f"folds/train length mismatch: {len(folds)} != {len(train)}")
    y_off = np.array([CLASSES.index(m) for m in train["model"]], dtype=np.int64)
    return train, folds, y_off


def load_novel_rows(
    data_dir: Path, official_texts: set[str]
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Load and decontaminate the two novel passage sources.

    Only parquet rows with ``pool_origin`` in ``NOVEL_ORIGINS`` are kept; the
    OLD open-pool rows (``open_pool_v16`` / ``both``) are deliberately excluded.
    Both sources are deduplicated by normalized text and any row whose
    normalized text equals an official train passage is rejected (there are
    zero by construction, but this is re-asserted here).

    Args:
        data_dir: holds ``ntl_stage1_pool_union.parquet`` and
            ``ntl_newauth_cg.csv``.
        official_texts: normalized text of ALL 2699 official rows, including
            every held-out fold row -- guarantees no eval-row text leaks into
            the novel training corpus.

    Returns:
        Tuple ``(texts, y, meta)``; texts is a list of raw passages, y an
        int64 ndarray of CLASSES indices, meta a provenance dictionary.

    Examples::

        >>> texts, y, meta = load_novel_rows(Path('/tmp/data'), set())  # doctest: +SKIP
        >>> len(texts) == len(y)  # doctest: +SKIP
        True
    """
    table = pq.read_table(
        data_dir / "ntl_stage1_pool_union.parquet",
        columns=["text", "model", "pool_origin"],
    )
    df = table.to_pandas()
    origin_counts = df["pool_origin"].value_counts().to_dict()
    novel = df[df["pool_origin"].isin(NOVEL_ORIGINS)]
    parquet_rows = int(len(novel))
    cg = pd.read_csv(data_dir / "ntl_newauth_cg.csv", usecols=["text", "model"])
    cg_rows = int(len(cg))
    pairs: list[tuple[str, str, str]] = []
    for text, model, origin in zip(
        novel["text"], novel["model"], novel["pool_origin"], strict=False
    ):
        pairs.append((str(text), str(model), f"parquet:{origin}"))
    for text, model in zip(cg["text"], cg["model"], strict=False):
        pairs.append((str(text), str(model), "cg_newauth"))

    seen: set[str] = set()
    texts: list[str] = []
    ys: list[int] = []
    by_source: dict[str, int] = {}
    n_official_dup = n_internal_dup = n_unknown_label = n_empty = 0
    for text, model, source in pairs:
        if model not in CLASSES:
            n_unknown_label += 1
            continue
        key = normalize_text(text)
        if not key:
            n_empty += 1
            continue
        if key in official_texts:
            n_official_dup += 1
            continue
        if key in seen:
            n_internal_dup += 1
            continue
        seen.add(key)
        texts.append(text)
        ys.append(CLASSES.index(model))
        by_source[source] = by_source.get(source, 0) + 1
    meta = {
        "parquet_rows_total": int(len(df)),
        "parquet_origin_counts": {str(k): int(v) for k, v in origin_counts.items()},
        "parquet_novel_rows": parquet_rows,
        "cg_rows": cg_rows,
        "kept_rows": len(texts),
        "dropped_official_overlap": n_official_dup,
        "dropped_internal_duplicate": n_internal_dup,
        "dropped_unknown_label": n_unknown_label,
        "dropped_empty": n_empty,
        "kept_by_source": by_source,
        "novel_origins": sorted(NOVEL_ORIGINS),
    }
    if n_official_dup:
        raise RuntimeError(f"novel corpus contains {n_official_dup} official rows -- refusing")
    return texts, np.array(ys, dtype=np.int64), meta


def build_novel_dataset(
    train_texts: set[str], novel_texts: list[str], novel_y: np.ndarray, cap: int
) -> dict[str, Any]:
    """Apply a deterministic balanced per-class cap to the novel corpus.

    Rows are shuffled with a fixed RNG per class before taking ``cap`` items, so
    the selection does not depend on source order (the CG file is appended
    after the parquet) and is reproducible across all five folds.

    Args:
        train_texts: normalized official text set (re-asserted clean).
        novel_texts: raw novel passages from :func:`load_novel_rows`.
        novel_y: CLASSES indices, same length as novel_texts.
        cap: maximum number of novel passages retained per class (0 = no cap).

    Returns:
        Dict with ``texts`` (list[str]), ``y`` (int ndarray), ``by_class``
        counts and ``dropped`` count.

    Examples::

        >>> d = build_novel_dataset(set(), ['a', 'b'], np.array([0, 0]), 1)
        >>> len(d['texts'])
        1
    """
    rng = np.random.default_rng(SEED)
    kept: list[str] = []
    kept_y: list[int] = []
    by_class: dict[str, int] = {}
    dropped = 0
    for c, name in enumerate(CLASSES):
        idx = np.where(novel_y == c)[0]
        idx = np.array([i for i in idx if normalize_text(novel_texts[i]) not in train_texts])
        if cap > 0 and len(idx) > cap:
            dropped += len(idx) - cap
            idx = rng.permutation(idx)[:cap]
        idx = rng.permutation(idx)
        by_class[name] = int(len(idx))
        for i in idx:
            kept.append(novel_texts[int(i)])
            kept_y.append(c)
    return {
        "texts": kept,
        "y": np.array(kept_y, dtype=np.int64),
        "by_class": by_class,
        "dropped_by_cap": int(dropped),
    }


class MeanPoolClassifier(nn.Module):
    """Decoder backbone + masked mean pooling + LayerNorm + 18-way linear head.

    Identical to ``tmp/346``: native embedding-model readout, all backbone
    parameters fine-tuned, one learned linear decision head.

    Args:
        backbone: HF Qwen3Model (base, no causal LM head).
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
    gradient_checkpointing: bool = False,
) -> dict[str, Any]:
    """Train one fold-held novel-pool classifier and save atomic logits.

    Training rows = the official rows OUTSIDE this fold + the novel corpus
    (class-capped). The fold's official rows are never used for gradient
    updates or for any fitting decision; they are only predicted at the end.

    Args:
        fold: utkarsh fold index (0-4) held out from training.
        data_dir: staged data with train.csv, folds.npy, the novel parquet and
            the novel-authorship CSV.
        model_dir: local directory containing Qwen3-Embedding-0.6B weights.
        out_dir: destination for ``novelpool_qwen3emb_oof_f{fold}.npy``,
            per-epoch checkpoints and fold metadata.
        cap: per-class novel row cap (default 2000).
        epochs: fine-tuning epochs (default 2).
        batch: per-device micro-batch size (default 8).
        lr: AdamW peak learning rate (default 2e-5).
        max_length: tokenization length (256).
        amp: ``bfloat16`` / ``float16`` / ``fp32`` autocast choice.
        max_train_rows: if >0, cap total training rows (smoke-test only).
        attn: HF attention implementation (``eager`` conservative default).
        pin_memory: whether to pin host tensors (off by default).
        log_every: loss logging frequency.
        nan_guard: skip non-finite batches instead of updating weights.
        gradient_checkpointing: recompute backbone activations to cut peak
            VRAM; forward already passes ``use_cache=False``.

    Returns:
        Dict with fold index, held-out argmax accuracy, row counts, novel
        provenance, checkpoint epoch and output path. All artifacts are
        written atomically.

    Examples::

        >>> train_fold(0, Path('/tmp/d'), Path('/tmp/m'), Path('/tmp/o'),
        ...            2000, 2, 8, 2e-5, 256, 'bfloat16', 0)['fold']  # doctest: +SKIP
        0
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    amp_dtype = torch.bfloat16 if amp == "bfloat16" else torch.float16
    amp_enabled = amp != "fp32"
    t0 = time.time()
    train, folds, y_off = load_official(data_dir)
    official_norm = {normalize_text(t) for t in train["text"]}
    novel_texts, novel_y, novel_meta = load_novel_rows(data_dir, official_norm)
    corpus = build_novel_dataset(official_norm, novel_texts, novel_y, cap)
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]

    texts = [str(train.iloc[i]["text"]) for i in tr] + corpus["texts"]
    labels = np.concatenate([y_off[tr], corpus["y"]]).astype(np.int64)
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
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = MeanPoolClassifier(backbone, hidden, len(CLASSES)).cuda()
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
    ckpt = out_dir / f"novelpool_qwen3emb_ckpt_f{fold}.pt"
    logits_path = out_dir / f"novelpool_qwen3emb_oof_f{fold}.npy"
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
        return {
            "fold": fold,
            "accuracy": float((logits.argmax(1) == y_off[te]).mean()),
            "rows": int(len(te)),
            "official_train_rows": int(len(tr)),
            "novel_train_rows": int(len(corpus["texts"])),
            "epoch_done": start_ep,
            "resumed": True,
            "novel_provenance": novel_meta,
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
    result = {
        "fold": fold,
        "accuracy": float((logits.argmax(1) == y_off[te]).mean()),
        "rows": int(len(te)),
        "official_train_rows": int(len(tr)),
        "novel_train_rows": int(len(corpus["texts"])),
        "novel_by_class": corpus["by_class"],
        "novel_dropped_by_cap": corpus["dropped_by_cap"],
        "novel_provenance": novel_meta,
        "epoch_done": epochs,
        "resumed": start_ep > 0,
        "nan_batches_skipped": n_nan,
        "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "path": str(logits_path),
    }
    atomic_write_json(out_dir / f"novelpool_qwen3emb_f{fold}_meta.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def assemble_oof(data_dir: Path, out_dir: Path, dest: Path) -> dict[str, Any]:
    """Assemble the five fold logit files into a full (2699,18) OOF matrix.

    Args:
        data_dir: directory holding ``folds.npy`` and ``train.csv``.
        out_dir: holds ``novelpool_qwen3emb_oof_f{fold}.npy`` (fold 0-4).
        dest: final full-matrix destination (atomically written).

    Returns:
        Dict with shape, per-fold row counts, overall argmax accuracy and
        destination path. Raises ``RuntimeError`` on missing fold files,
        shape mismatch or any NaN/Inf (no imputation).

    Examples::

        >>> assemble_oof(Path('/tmp/d'), Path('/tmp/o'), Path('/tmp/oof.npy'))  # doctest: +SKIP
        {'shape': [2699, 18], ...}
    """
    train, folds, y = load_official(data_dir)
    full = np.full((len(train), len(CLASSES)), np.nan, dtype=np.float32)
    rows: dict[str, int] = {}
    for f in range(5):
        p = out_dir / f"novelpool_qwen3emb_oof_f{f}.npy"
        if not p.exists():
            raise RuntimeError(f"missing fold logits {p} -- refusing to impute")
        lg = np.load(p)
        idx = np.where(folds == f)[0]
        if lg.shape != (len(idx), len(CLASSES)):
            raise RuntimeError(f"fold {f}: shape {lg.shape} != {(len(idx), len(CLASSES))}")
        full[idx] = lg
        rows[str(f)] = int(len(idx))
    if not np.isfinite(full).all():
        raise RuntimeError("OOF matrix has NaN/Inf rows -- refusing to impute")
    atomic_save_npy(dest, full)
    return {
        "shape": list(full.shape),
        "rows_per_fold": rows,
        "argmax_accuracy": round(float((full.argmax(1) == y).mean()), 6),
        "path": str(dest),
    }


def verify_data(data_dir: Path) -> dict[str, Any]:
    """Report novel-data provenance without touching CUDA or training.

    Args:
        data_dir: staged data directory.

    Returns:
        Dictionary with official row count, novel row count, per-origin counts
        and the class-capped row count used for training.

    Examples::

        >>> verify_data(Path('/tmp/ntl/novelqwen/data'))['novel_kept']  # doctest: +SKIP
        103369
    """
    train, folds, _ = load_official(data_dir)
    official_norm = {normalize_text(t) for t in train["text"]}
    texts, y, meta = load_novel_rows(data_dir, official_norm)
    corpus = build_novel_dataset(official_norm, texts, y, 2000)
    return {
        "official_rows": int(len(train)),
        "folds": [int((folds == f).sum()) for f in range(5)],
        "novel_kept": len(texts),
        "novel_meta": meta,
        "capped_2000_per_class": len(corpus["texts"]),
        "capped_by_class": corpus["by_class"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: verify data, train one fold, or assemble all five OOF logits.

    Args:
        argv: optional argument list (defaults to ``sys.argv[1:]``).
            ``--fold 0..4`` trains one fold; ``--fold -1`` assembles;
            ``--verify-only`` prints data provenance and returns.

    Returns:
        0 on success; 2 when CUDA is unavailable or arguments are invalid.

    Examples::

        >>> main(['--fold', '9'])  # doctest: +SKIP
        2
        >>> main(['--verify-only'])  # doctest: +SKIP
        0
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, default=-1, help="0..4 train; -1 assemble OOF")
    parser.add_argument("--data", type=Path, default=Path("/tmp/ntl/novelqwen/data"))
    parser.add_argument("--model", type=Path, default=Path("/tmp/ntl/novelqwen/model"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/ntl/novelqwen/out"))
    parser.add_argument(
        "--dest", type=Path, default=Path("/tmp/ntl/novelqwen/out/novelpool_qwen3emb_oof.npy")
    )
    parser.add_argument("--cap", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--amp", choices=("bfloat16", "float16", "fp32"), default="bfloat16")
    parser.add_argument("--max-train-rows", type=int, default=0, help="smoke-test row cap")
    parser.add_argument("--attn", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--nan-guard", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_only:
        print(json.dumps(verify_data(args.data), indent=2))
        return 0
    if args.fold < -1 or args.fold > 4:
        print("ERROR: --fold must be 0..4 or -1 (assemble)", file=sys.stderr)
        return 2
    if args.fold >= 0 and not torch.cuda.is_available():
        print("ERROR: CUDA unavailable", file=sys.stderr)
        return 2
    if args.fold >= 0:
        print(
            json.dumps(
                train_fold(
                    args.fold, args.data, args.model, args.out, args.cap, args.epochs,
                    args.batch, args.lr, args.max_length, args.amp, args.max_train_rows,
                    args.attn, args.pin_memory, args.log_every, args.nan_guard,
                    args.gradient_checkpointing,
                ),
                indent=2,
            )
        )
    else:
        print(json.dumps(assemble_oof(args.data, args.out, args.dest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
