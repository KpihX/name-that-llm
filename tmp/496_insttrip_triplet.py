#!/usr/bin/env python3
"""exp496 remote GPU job: INSTANCE-level same-prompt triplet fine-tune.

PRE-DECLARED CONFIGURATION (no eval tuning; fixed before any score is observed):
  backbone Qwen3-Embedding-0.6B (Qwen3-0.6B base, mean-pooled last layer, 1024-d).
  For every fit row the triplet is:
    anchor = the row,
    positive = a passage of a DIFFERENT model from the SAME prompt,
    negative = a passage of the SAME model from a DIFFERENT prompt
               (fallback: random different-model/different-prompt).
  Triplet margin 0.5 on L2-normalised pooled features, 2 epochs, batch 8 triples,
  AdamW lr 2e-5, max_length 288, seed 496.  Five prompt-disjoint utkarsh folds:
  for fold f the encoder AND the centred 18-way ridge readout are fit ONLY on rows
  with folds != f AND NOT in outer0 (outer0 labels are never touched during fit,
  giving a clean F1 guard).  Every held fold row is scored by its fold model.
  Centering uses label-free inferred prompt groups (k=100, tmp/257) and no labels.

  This is the complement of exp490 (family-level triplets) and of exp449
  (instance triplets on ModernBERT): only the backbone and the triplet polarity
  change; readout and gate stay identical.

Outputs (atomic): per-fold OOF fragments, final (2699,18) finite log-prob OOF in
canonical CLASSES column order, per-fold meta and one final meta.  Heavy compute
runs ONLY on the assigned xssh host under /tmp/ntl/insttrip; <=80% VRAM.
Atomic checkpoints after every epoch and after every fold permit clean resume.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

VRAM_FRACTION = 0.80


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_cuda() -> bool:
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable; heavy compute is remote-only", file=sys.stderr)
        return False
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    return True


def tokenize_all(tok, texts: list[str], max_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-length tokenization of all passages once (no per-step tokenizer cost)."""
    ids = np.zeros((len(texts), max_length), dtype=np.int32)
    mask = np.zeros((len(texts), max_length), dtype=np.int32)
    bs = 512
    for start in range(0, len(texts), bs):
        enc = tok(texts[start:start + bs], truncation=True, max_length=max_length,
                  padding="max_length", return_tensors="pt")
        ids[start:start + bs] = enc["input_ids"].numpy()
        mask[start:start + bs] = enc["attention_mask"].numpy()
    return ids, mask


def pooled(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pooled last hidden state over real tokens (label-free)."""
    last = model(input_ids=ids, attention_mask=mask).last_hidden_state
    w = mask.unsqueeze(-1).to(last.dtype)
    return (last * w).sum(1) / w.sum(1).clamp(min=1.0)


def build_triplets(
    y: np.ndarray, prompts: np.ndarray, fit_rows: np.ndarray, seed: int
) -> tuple[np.ndarray, int]:
    """anchor; positive = different model SAME prompt; negative = same model DIFFERENT prompt.

    Returns (triples, n_skipped).  Anchors without a same-prompt different-model
    positive are skipped (no fallback on the positive: that would break the
    pre-declared same-prompt hypothesis).  A missing same-model different-prompt
    negative falls back to a random different-model/different-prompt row.
    """
    rng = np.random.default_rng(seed)
    by_model: dict[int, list[int]] = {}
    by_prompt: dict[str, list[int]] = {}
    for i in fit_rows:
        by_model.setdefault(int(y[i]), []).append(int(i))
        by_prompt.setdefault(str(prompts[i]), []).append(int(i))
    triples: list[tuple[int, int, int]] = []
    skipped = 0
    for i in fit_rows:
        mi, pi = int(y[i]), str(prompts[i])
        same_prompt_diff_model = [j for j in by_prompt[pi] if int(y[j]) != mi]
        if not same_prompt_diff_model:
            skipped += 1
            continue
        same_model_diff_prompt = [j for j in by_model[mi] if str(prompts[j]) != pi]
        pos = int(same_prompt_diff_model[rng.integers(len(same_prompt_diff_model))])
        if same_model_diff_prompt:
            neg = int(same_model_diff_prompt[rng.integers(len(same_model_diff_prompt))])
        else:
            # pre-declared fallback: random different-model/different-prompt
            cand = [j for j in fit_rows if int(y[j]) != mi and str(prompts[j]) != pi]
            if not cand:
                skipped += 1
                continue
            neg = int(cand[rng.integers(len(cand))])
        triples.append((int(i), pos, neg))
    out = np.asarray(triples, dtype=np.int32)
    if out.ndim != 2 or out.shape[1] != 3 or len(out) == 0:
        raise RuntimeError("empty instance-triplet set")
    return out, skipped


def log_softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax in pure numpy (no scipy on remote)."""
    m = scores.max(axis=1, keepdims=True)
    z = scores - m
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def ridge_readout(
    Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray, lam: float, k: int
) -> np.ndarray:
    """Balanced centred linear readout; returns finite log-probabilities (n_ev, k)."""
    Y = np.eye(k, dtype=np.float64)[ytr]
    counts = np.bincount(ytr, minlength=k).astype(np.float64)
    class_w = len(ytr) / (k * np.maximum(counts, 1.0))
    w = class_w[ytr]
    A = Xtr.T @ (w[:, None] * Xtr) + lam * np.eye(Xtr.shape[1])
    B = Xtr.T @ (w[:, None] * Y)
    W = np.linalg.solve(A, B)
    return log_softmax(Xev @ W)


def extract_features(model, ids: torch.Tensor, mask: torch.Tensor, n: int,
                     batch: int, bf16: bool) -> np.ndarray:
    """Fold-specific pooled features for ALL n rows, in train-row order."""
    hidden = int(model.config.hidden_size)
    X = np.zeros((n, hidden), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, n, batch):
            sl = slice(s, min(s + batch, n))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                f = pooled(model, ids[sl], mask[sl])
            X[sl] = f.float().cpu().numpy()
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite pooled features")
    return X


def load_model(model_dir: Path, bf16: bool):
    """Load Qwen3 base encoder with transformers 4.x (torch_dtype) or 5.x (dtype)."""
    import transformers
    dt = torch.bfloat16 if bf16 else torch.float32
    major = int(str(transformers.__version__).split(".")[0])
    kw = {"dtype": dt} if major >= 5 else {"torch_dtype": dt}
    return AutoModel.from_pretrained(str(model_dir), **kw).cuda()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="indir", type=Path, default=Path("/tmp/ntl/insttrip/in"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ntl/insttrip/out"))
    ap.add_argument("--model", type=Path, default=Path("/tmp/ntl/insttrip/model"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=288)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=496)
    ap.add_argument("--probe-steps", type=int, default=0,
                    help="if >0, run only N steps, report peak VRAM and exit")
    args = ap.parse_args(argv)

    if not check_cuda():
        return 2
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((args.indir / "canonical_classes.json").read_text())
    K = len(classes)
    assert K == 18
    train = pd.read_csv(args.indir / "train.csv")
    folds = np.load(args.indir / "folds.npy")
    row_gid = np.load(args.indir / "row_gid.npy")
    m0 = np.load(args.indir / "outer0_mask.npy").astype(bool)
    n = len(train)
    assert len(folds) == n and len(row_gid) == n and len(m0) == n
    y = np.array([classes.index(m) for m in train["model"]], dtype=np.int64)
    prompts = train["prompt_id"].astype(str).values
    tok = AutoTokenizer.from_pretrained(str(args.model))
    ids, mask = tokenize_all(tok, [str(t) for t in train["text"]], args.max_len)
    ids_t = torch.from_numpy(ids).cuda(non_blocking=True)
    mask_t = torch.from_numpy(mask).cuda(non_blocking=True)
    bf16 = bool(torch.cuda.is_bf16_supported())
    print(f"staged n={n} K={K} folds={np.bincount(folds).tolist()} outer0={int(m0.sum())} "
          f"max_len={args.max_len} bf16={bf16}", flush=True)

    # ---- probe: one fold's first steps + a feature-extraction batch, then exit ----
    if args.probe_steps:
        probe_fit = np.where((folds != 0) & ~m0)[0]
        triples, skipped = build_triplets(y, prompts, probe_fit, args.seed)
        model = load_model(args.model, bf16)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        torch.cuda.reset_peak_memory_stats()
        model.train()
        order = np.random.default_rng(args.seed).permutation(len(triples))
        for s in range(args.probe_steps):
            idx = order[s * args.batch:(s + 1) * args.batch]
            ta, tp, tn = (triples[idx, j] for j in range(3))
            ids_b = torch.cat([ids_t[ta], ids_t[tp], ids_t[tn]], dim=0)
            mask_b = torch.cat([mask_t[ta], mask_t[tp], mask_t[tn]], dim=0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                fb = pooled(model, ids_b, mask_b)
            bs = len(idx)
            fa, fp, fn = fb[:bs], fb[bs:2 * bs], fb[2 * bs:]
            loss = torch.nn.functional.triplet_margin_loss(
                torch.nn.functional.normalize(fa),
                torch.nn.functional.normalize(fp),
                torch.nn.functional.normalize(fn), margin=args.margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if s >= 1:
                print(f"PROBE step {s+1}: loss={float(loss):.4f} "
                      f"peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB "
                      f"({100*torch.cuda.max_memory_allocated()/1024**3/24:.1f}%)", flush=True)
        del model, opt
        torch.cuda.empty_cache()
        return 0

    oof = np.full((n, K), np.nan, dtype=np.float32)
    fold_meta: dict[str, dict] = {}
    for f in range(5):
        frag = args.out / f"496_oof_fold{f}.npy"
        if frag.exists():
            arr = np.load(frag)
            ev = np.where(folds == f)[0]
            oof[ev] = arr.reshape(-1, K)
            print(f"fold {f}: resumed from fragment", flush=True)
            fold_meta[str(f)] = {"resumed": True}
            continue
        fit = np.where((folds != f) & ~m0)[0]
        ev = np.where(folds == f)[0]
        if (m0[ev]).any():
            # outer0 rows in this fold are evaluated but never seen in fit -> clean
            pass
        triples, skipped = build_triplets(y, prompts, fit, args.seed + f)
        torch.manual_seed(args.seed + f)
        np.random.seed(args.seed + f)
        model = load_model(args.model, bf16)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = int(np.ceil(len(triples) / args.batch)) * args.epochs
        sched = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1.0, end_factor=0.1, total_iters=max(total_steps, 1))
        ckpt = args.out / f"496_ckpt_fold{f}.pt"
        start_epoch = 0
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            start_epoch = int(state["epoch"])
            print(f"fold {f}: resumed epoch {start_epoch}/{args.epochs}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        for ep in range(start_epoch, args.epochs):
            model.train()
            order = np.random.default_rng(args.seed + 100 * f + ep).permutation(len(triples))
            running, nb = 0.0, 0
            for s in range(0, len(order), args.batch):
                idx = order[s:s + args.batch]
                ta, tp, tn = (triples[idx, j] for j in range(3))
                ids_b = torch.cat([ids_t[ta], ids_t[tp], ids_t[tn]], dim=0)
                mask_b = torch.cat([mask_t[ta], mask_t[tp], mask_t[tn]], dim=0)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    fb = pooled(model, ids_b, mask_b)
                bs = len(idx)
                fa, fp, fn = fb[:bs], fb[bs:2 * bs], fb[2 * bs:]
                loss = torch.nn.functional.triplet_margin_loss(
                    torch.nn.functional.normalize(fa),
                    torch.nn.functional.normalize(fp),
                    torch.nn.functional.normalize(fn), margin=args.margin)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                running += float(loss.detach())
                nb += 1
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": ep + 1}, tmp)
            os.replace(tmp, ckpt)
            print(f"fold {f} epoch {ep+1}/{args.epochs} loss={running/max(nb,1):.4f} "
                  f"elapsed={time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
                  flush=True)
        X = extract_features(model, ids_t, mask_t, n, 32, bf16)
        del model, opt, sched
        torch.cuda.empty_cache()
        Xc = X.copy()
        for g in np.unique(row_gid):
            ix = np.where(row_gid == g)[0]
            Xc[ix] -= X[ix].mean(0)
        logp = ridge_readout(Xc[fit].astype(np.float64), y[fit],
                             Xc[ev].astype(np.float64), args.lam, K).astype(np.float32)
        if not np.isfinite(logp).all():
            raise RuntimeError(f"non-finite fold {f} log-probs")
        oof[ev] = logp
        atomic_npy(frag, logp)
        fold_meta[str(f)] = {
            "n_fit": int(len(fit)), "n_eval": int(len(ev)),
            "n_outer0_in_eval": int(m0[ev].sum()),
            "outer0_in_fit": int(m0[fit].sum()),
            "n_triplets": int(len(triples)), "n_skipped_anchors": int(skipped),
            "held_argmax_ba": float((logp.argmax(1) == y[ev]).mean()),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "epochs": args.epochs,
        }
        print(f"fold {f}: held argmax BA={fold_meta[str(f)]['held_argmax_ba']:.6f} "
              f"fit={len(fit)} outer0_fit={int(m0[fit].sum())} skipped={skipped}", flush=True)

    if not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF: NaN rows remain")
    atomic_npy(args.out / "496_oof.npy", oof)
    meta = {
        "script": "496_insttrip_triplet.py",
        "model": str(args.model),
        "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                   "margin": args.margin, "max_len": args.max_len, "lam": args.lam,
                   "seed": args.seed, "bf16": bf16, "vram_cap_fraction": VRAM_FRACTION},
        "triplet_rule": "anchor; positive = different model SAME prompt; "
                        "negative = same model DIFFERENT prompt (fallback: random "
                        "different-model/different-prompt)",
        "fit_rule": "folds != f AND NOT outer0 (outer0 labels never used in fit)",
        "readout": "label-free k=100 inferred-group centering + balanced ridge, "
                   "fit on folds != f and not outer0 only",
        "classes": classes,
        "folds": fold_meta,
        "full_argmax_ba": float((oof.argmax(1) == y).mean()),
        "outer0_argmax_ba": float((oof[m0].argmax(1) == y[m0]).mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(args.out / "496_final_meta.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("classes", "folds")}, indent=2),
          flush=True)
    (args.out / "496_DONE.flag").write_text(f"{time.time()}\n")
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
