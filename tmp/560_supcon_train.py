#!/usr/bin/env python3
"""exp560 remote GPU job: SUPERVISED CONTRASTIVE (SupCon) fine-tune of Qwen3-Embedding-0.6B.

PRE-DECLARED CONFIGURATION (no eval tuning):
  Backbone Qwen3-Embedding-0.6B, mean-pooled last hidden state, L2-normalised.
  SupCon: for each anchor i, positives = OTHER rows with the SAME 18-way model
  label (a different prompt, since each fit prompt group holds one row per
  model), negatives = every other row in the batch.  similarity = cosine on
  mean-pooled normalised features, temperature tau = 0.07 (pre-declared).
  loss = mean_i [ log sum_{j!=i} exp(sim_ij/tau) - log sum_{j: y_j=y_i, j!=i}
  exp(sim_ij/tau) ].  A batch is `batch` prompt groups of 18 rows; with batch>=2
  every anchor has exactly (batch-1) positives.  This clusters by model identity
  ACROSS prompts, distinct from pointwise CE, family/instance triplets,
  prompt-adversarial, multitask and listwise objectives.
  2 epochs, AdamW lr 2e-5, max_len 288, bf16, gradient checkpointing, batch 2
  prompt groups, seed 560.  Five prompt-disjoint utkarsh folds: for fold f the
  encoder AND the centred 18-way balanced-ridge readout are fit ONLY on rows
  with folds != f; every held-fold row is scored by the fold-specific model.
  Centering uses label-free inferred prompt groups (k=100, tmp/257), no labels.

Outputs (atomic): per-epoch checkpoints, per-fold OOF fragments, final
(2699,18) finite log-prob OOF in canonical CLASSES column order, per-fold meta
and one final meta.  Heavy compute runs ONLY on the assigned xssh host under
/tmp/ntl/supcon/; <=80% VRAM.  Atomic checkpoints permit clean resume.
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
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

VRAM_FRACTION = 0.80
TAU = 0.07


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
    last = model(input_ids=ids, attention_mask=mask).last_hidden_state
    w = mask.unsqueeze(-1).to(last.dtype)
    return (last * w).sum(1) / w.sum(1).clamp(min=1.0)


def supcon_loss(feats: torch.Tensor, y: torch.Tensor, tau: float) -> torch.Tensor:
    """Supervised contrastive loss on mean-pooled normalised features.

    feats (Nb, H), y (Nb,) with Nb = batch * 18.  For anchor i the positives are
    rows j != i with y[j] == y[i]; negatives are all rows j != i.  similarity
    is cosine (normalised features dot product) divided by tau.
    """
    f = F.normalize(feats.float(), p=2, dim=1)
    sim = (f @ f.T) / tau                                   # (Nb, Nb), cosine/tau
    nb = sim.shape[0]
    eye = torch.eye(nb, dtype=torch.bool, device=sim.device)
    allow = ~eye
    pos = (y[:, None] == y[None, :]) & allow
    if pos.sum(1).min().item() < 1:
        raise RuntimeError("SupCon anchor without a positive; batch must be >=2 groups")
    log_all = torch.logsumexp(sim.masked_fill(~allow, -1e9), dim=1)
    log_pos = torch.logsumexp(sim.masked_fill(~pos, -1e9), dim=1)
    return (log_all - log_pos).mean()


def log_softmax(scores: np.ndarray) -> np.ndarray:
    m = scores.max(axis=1, keepdims=True)
    z = scores - m
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def ridge_readout(Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray,
                  lam: float, k: int) -> np.ndarray:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="indir", type=Path, default=Path("/tmp/ntl/supcon/in"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ntl/supcon/out"))
    ap.add_argument("--model", type=Path, default=Path("/tmp/ntl/ntl06b/model"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2, help="prompt groups per optimizer step")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--max-len", type=int, default=288)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=560)
    ap.add_argument("--probe-steps", type=int, default=0,
                    help="if >0 run only N steps, report peak VRAM and exit")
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
    n = len(train)
    assert len(folds) == n and len(row_gid) == n
    y = np.array([classes.index(m) for m in train["model"]], dtype=np.int64)
    prompts = train["prompt_id"].astype(str).values
    tok = AutoTokenizer.from_pretrained(str(args.model))
    ids, mask = tokenize_all(tok, [str(t) for t in train["text"]], args.max_len)
    ids_t = torch.from_numpy(ids).cuda(non_blocking=True)
    mask_t = torch.from_numpy(mask).cuda(non_blocking=True)
    bf16 = bool(torch.cuda.is_bf16_supported())
    print(f"staged n={n} K={K} folds={np.bincount(folds).tolist()} "
          f"max_len={args.max_len} bf16={bf16} groups/step={args.batch} tau={args.tau}",
          flush=True)

    oof = np.full((n, K), np.nan, dtype=np.float32)
    fold_meta: dict[str, dict] = {}
    for f in range(5):
        frag = args.out / f"560_oof_fold{f}.npy"
        if frag.exists():
            arr = np.load(frag)
            ev = np.where(folds == f)[0]
            if arr.shape == (len(ev), K):
                oof[ev] = arr
                print(f"fold {f}: resumed from fragment", flush=True)
                fold_meta[str(f)] = {"resumed": True}
                continue
        fit = np.where(folds != f)[0]
        ev = np.where(folds == f)[0]
        fit_groups = [np.where(prompts[fit] == p)[0] for p in dict.fromkeys(prompts[fit])]
        fit_groups = [g for g in fit_groups if len(g) == 18]
        if len(fit_groups) < 10:
            raise RuntimeError(f"fold {f}: too few complete fit groups ({len(fit_groups)})")
        group_rows = np.asarray([fit[gi] for gi in fit_groups], dtype=np.int32)  # (G,18)
        group_y = y[group_rows]
        G = group_rows.shape[0]

        torch.manual_seed(args.seed + f)
        np.random.seed(args.seed + f)
        model = AutoModel.from_pretrained(
            str(args.model), torch_dtype=torch.bfloat16 if bf16 else torch.float32
        ).cuda()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        total_steps = int(np.ceil(G / args.batch)) * args.epochs
        sched = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1.0, end_factor=0.1, total_iters=max(total_steps, 1)
        )
        ckpt = args.out / f"560_ckpt_fold{f}.pt"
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
            order = np.random.default_rng(args.seed + 100 * f + ep).permutation(G)
            running, nb = 0.0, 0
            # Drop the final partial group batch: a lone prompt group has no
            # same-label positive partner (one prompt in train has 17 rows, so
            # G can be odd).  This is a fixed structural rule, not score tuning.
            for s in range(0, len(order) - args.batch + 1, args.batch):
                sel = order[s:s + args.batch]
                if len(sel) < args.batch:
                    continue
                rows = group_rows[sel].reshape(-1)              # (B*18,)
                ty = torch.from_numpy(group_y[sel].reshape(-1).astype(np.int64)).cuda()
                ids_b = ids_t[rows]
                mask_b = mask_t[rows]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    fb = pooled(model, ids_b, mask_b)
                    loss = supcon_loss(fb, ty, args.tau)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                running += float(loss.detach())
                nb += 1
                if args.probe_steps and nb >= args.probe_steps:
                    print(f"PROBE fold {f} steps={nb} loss={running/nb:.4f} "
                          f"peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB", flush=True)
                    return 0
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": ep + 1}, tmp)
            os.replace(tmp, ckpt)
            print(f"fold {f} epoch {ep+1}/{args.epochs} loss={running/max(nb,1):.4f} "
                  f"elapsed={time.time()-t0:.0f}s "
                  f"peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB", flush=True)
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
            "n_fit": int(len(fit)), "n_eval": int(len(ev)), "n_groups": int(G),
            "held_argmax_ba": float((logp.argmax(1) == y[ev]).mean()),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "epochs": args.epochs,
        }
        print(f"fold {f}: held argmax BA={fold_meta[str(f)]['held_argmax_ba']:.6f}", flush=True)

    if not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF: NaN rows remain")
    atomic_npy(args.out / "560_oof.npy", oof)
    meta = {
        "script": "560_supcon_train.py",
        "model": str(args.model),
        "config": {"epochs": args.epochs, "batch_groups": args.batch, "lr": args.lr,
                   "tau": args.tau, "max_len": args.max_len, "lam": args.lam,
                   "seed": args.seed, "bf16": bf16, "vram_cap_fraction": VRAM_FRACTION},
        "objective": "SupCon: mean over anchors of log(sum_all!=i exp(sim/tau)) "
                     "- log(sum_same-label!=i exp(sim/tau)); cosine on mean-pooled "
                     "normalised features; tau=0.07; positives are the same model "
                     "in a different prompt (batch = prompt groups of 18)",
        "readout": "label-free k=100 inferred-group centering + balanced ridge, "
                   "fit on folds != f only",
        "classes": classes,
        "folds": fold_meta,
        "full_argmax_ba": float((oof.argmax(1) == y).mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(args.out / "560_final_meta.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("classes", "folds")}, indent=2),
          flush=True)
    (args.out / "560_DONE.flag").write_text(f"{time.time()}\n")
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
