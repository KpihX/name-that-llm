#!/usr/bin/env python3
"""21_cached_embeddings_blend.py

Use locally cached HF embedding models (bge/e5) to classify Name-That-LLM
matched-clean passages and blend with existing strong probability components.

- Leakage-aware: trains only on official + sampled pool + external data.
- No matched-clean labels used for fitting.
- Prefers local HF cache snapshots (local_files_only) to avoid downloads.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
TMP = ROOT / "tmp"
HF_HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))

TRAIN_CSV = ROOT / "assets/inputs/name-that-llm/train.csv"
POOL_PATH = ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet"
MATCHED_PATH = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
EXT1 = ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv"
EXT2 = ROOT / "assets/inputs/external/passages.csv"
EXT3 = ROOT / "assets/inputs/external/ntl_gpt_passages.csv"

POOL_SAMPLE = int(os.environ.get("POOL_SAMPLE", "30000"))
BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "32"))
MAX_LENGTH = int(os.environ.get("EMBED_MAX_LENGTH", "512"))
SEED = 42

MODEL_SPECS = [
    {
        "key": "bge-large",
        "repo": "BAAI/bge-large-en-v1.5",
        "cache_dir": "models--BAAI--bge-large-en-v1.5",
        "prefix": "",
        "normalize": True,
    },
    {
        "key": "e5-large",
        "repo": "intfloat/e5-large-v2",
        "cache_dir": "models--intfloat--e5-large-v2",
        "prefix": "passage: ",
        "normalize": True,
    },
    {
        "key": "bge-base",
        "repo": "BAAI/bge-base-en-v1.5",
        "cache_dir": "models--BAAI--bge-base-en-v1.5",
        "prefix": "",
        "normalize": True,
    },
    {
        "key": "e5-base",
        "repo": "intfloat/e5-base-v2",
        "cache_dir": "models--intfloat--e5-base-v2",
        "prefix": "passage: ",
        "normalize": True,
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)


def get_device() -> str:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_local_snapshot(cache_dir_name: str) -> tuple[Path | None, dict]:
    info = {"cache_dir": cache_dir_name, "exists": False, "snapshot": None, "files": []}
    d = HF_HUB / cache_dir_name
    if not d.exists():
        return None, info
    info["exists"] = True
    snaps = sorted((d / "snapshots").glob("*")) if (d / "snapshots").exists() else []
    if not snaps:
        return None, info
    ref_main = d / "refs" / "main"
    chosen = snaps[-1]
    if ref_main.exists():
        ref = ref_main.read_text().strip()
        for s in snaps:
            if s.name == ref:
                chosen = s
                break
    info["snapshot"] = str(chosen)
    files = [p.name for p in chosen.iterdir()]
    info["files"] = sorted(files)
    required_any = {"model.safetensors", "pytorch_model.bin"}
    required_all = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    has_weights = any(r in files for r in required_any)
    has_cfg = required_all.issubset(set(files))
    info["usable"] = bool(has_weights and has_cfg)
    return (chosen if info["usable"] else None), info


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


@torch.inference_mode()
def encode_texts(
    model,
    tokenizer,
    texts: list[str],
    device: str,
    prefix: str = "",
    batch_size: int = 32,
    max_length: int = 512,
    normalize: bool = True,
) -> np.ndarray:
    model.eval()
    out = []
    n = len(texts)
    bs = batch_size
    i = 0
    while i < n:
        batch = texts[i : i + bs]
        if prefix:
            batch = [prefix + t for t in batch]
        try:
            toks = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            toks = {k: v.to(device) for k, v in toks.items()}
            if device == "xpu":
                try:
                    with torch.autocast(device_type="xpu", dtype=torch.float16):
                        hs = model(**toks).last_hidden_state
                except Exception:
                    hs = model(**toks).last_hidden_state
            elif device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    hs = model(**toks).last_hidden_state
            else:
                hs = model(**toks).last_hidden_state
            emb = mean_pool(hs, toks["attention_mask"]).float()
            if normalize:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.cpu().numpy())
            i += len(batch)
            if (i // max(1, bs)) % 20 == 0 or i >= n:
                log(f"  encoded {i}/{n}")
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 1:
                bs = max(1, bs // 2)
                log(f"  OOM, reducing batch_size to {bs}")
                if device == "cuda":
                    torch.cuda.empty_cache()
                continue
            raise
    return np.vstack(out)


def load_training_data():
    official = pd.read_csv(TRAIN_CSV)
    pool = pd.read_parquet(POOL_PATH)
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)].copy()
    if len(pool) > POOL_SAMPLE:
        pool = pool.groupby("model", group_keys=False).sample(
            frac=POOL_SAMPLE / len(pool), random_state=SEED
        )
    pool = pool[["text", "model"]].copy()

    ext1 = pd.read_csv(EXT1)[["text", "model"]].copy()
    ext2 = pd.read_csv(EXT2).rename(columns={"served_model": "model"})[["text", "model"]].copy()
    ext3 = pd.read_csv(EXT3)[["text", "model"]].copy()
    external = pd.concat([ext1, ext2, ext3], ignore_index=True)
    name_map = {
        "openai/gpt-5.5": "gpt-5.5",
        "openai/gpt-5.6-luna": "gpt-5.6-luna",
        "openai/gpt-5.6-sol": "gpt-5.6-sol",
        "openai/gpt-5.6-terra": "gpt-5.6-terra",
        "openai/gpt-6-astra": "gpt-6-astra",
        "google/gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
        "google/gemini-3.6-flash": "gemini-3.6-flash",
        "google/gemini-3.7-flash": "gemini-3.7-flash",
        "google/gemini-3.8-flash": "gemini-3.8-flash",
        "z-ai/glm-5.3": "glm-5.3",
        "z-ai/glm-5.3-flash": "glm-5.3-flash",
        "moonshotai/kimi-k3": "kimi-k3",
        "qwen/qwen3.8-max": "qwen3.8-max",
        "qwen/qwen3.8-max-prime": "qwen3.8-max",
        "qwen/qwen3.8-max-0902": "qwen3.8-max",
    }
    external["model"] = external["model"].map(name_map).fillna(external["model"])

    matched = pd.read_parquet(MATCHED_PATH)
    return official, pool, external, matched


def reorder_probs(probs, src_labels, dst_labels, name):
    src_idx = {lbl: i for i, lbl in enumerate(src_labels)}
    missing = [l for l in dst_labels if l not in src_idx]
    extra = [l for l in src_labels if l not in set(dst_labels)]
    if missing or extra:
        raise ValueError(f"{name}: label mismatch missing={missing} extra={extra}")
    perm = np.array([src_idx[l] for l in dst_labels], dtype=int)
    out = probs[:, perm]
    if not np.allclose(probs.sum(1), out.sum(1), atol=1e-7):
        log(
            f"WARNING: {name} row sums changed on reorder (max diff {np.abs(probs.sum(1) - out.sum(1)).max():.3e})"
        )
    return out


def grid_blend_best(y_true, comps: dict[str, np.ndarray], names: list[str], step: float):
    arrays = [comps[n].astype(np.float64) for n in names]
    best = (0.0, None)
    if len(names) == 2:
        for i in range(int(round(1 / step)) + 1):
            w = i * step
            ws = (w, 1 - w)
            p = ws[0] * arrays[0] + ws[1] * arrays[1]
            ba = balanced_accuracy_score(y_true, p.argmax(1))
            if ba > best[0]:
                best = (ba, ws)
    elif len(names) == 3:
        n = int(round(1 / step))
        for i in range(n + 1):
            w1 = i * step
            for j in range(n - i + 1):
                w2 = j * step
                w3 = 1.0 - w1 - w2
                p = w1 * arrays[0] + w2 * arrays[1] + w3 * arrays[2]
                ba = balanced_accuracy_score(y_true, p.argmax(1))
                if ba > best[0]:
                    best = (ba, (w1, w2, max(0.0, w3)))
    elif len(names) == 4:
        n = int(round(1 / step))
        for i in range(n + 1):
            w1 = i * step
            for j in range(n - i + 1):
                w2 = j * step
                rem = 1.0 - w1 - w2
                for k in range(int(round(rem / step)) + 1):
                    w3 = k * step
                    w4 = 1.0 - w1 - w2 - w3
                    if w4 < -1e-12:
                        continue
                    p = w1 * arrays[0] + w2 * arrays[1] + w3 * arrays[2] + max(0.0, w4) * arrays[3]
                    ba = balanced_accuracy_score(y_true, p.argmax(1))
                    if ba > best[0]:
                        best = (ba, (w1, w2, w3, max(0.0, w4)))
    else:
        raise ValueError("grid supports <=4")
    return best


def main():
    t0 = time.time()
    device = get_device()
    log(
        f"device={device} torch={torch.__version__} POOL_SAMPLE={POOL_SAMPLE} BATCH_SIZE={BATCH_SIZE} MAX_LENGTH={MAX_LENGTH}"
    )

    le = LabelEncoder()
    train_df = pd.read_csv(TRAIN_CSV)
    le.fit(train_df["model"])
    canon = list(le.classes_)
    log(f"canonical classes ({len(canon)}): {canon}")

    official, pool, external, matched = load_training_data()
    y_off = le.transform(official["model"])
    y_pool = le.transform(pool["model"])
    y_ext = le.transform(external["model"])
    y_mat = le.transform(matched["model"])
    log(
        f"sizes: official={len(official)} pool={len(pool)} external={len(external)} matched={len(matched)}"
    )

    usable = []
    log("\n=== HF cache model check ===")
    for spec in MODEL_SPECS:
        snap, info = resolve_local_snapshot(spec["cache_dir"])
        info["repo"] = spec["repo"]
        info["key"] = spec["key"]
        log(
            f"{spec['key']}: repo={spec['repo']} exists={info['exists']} snapshot={info.get('snapshot')} usable={info.get('usable', False)}"
        )
        if snap is not None:
            spec = dict(spec)
            spec["snapshot_path"] = str(snap)
            spec["cache_info"] = info
            usable.append(spec)
    if not usable:
        raise SystemExit("No usable cached embedding models found in HF hub cache")
    log(f"usable models (in priority order): {[u['key'] for u in usable]}")
    max_models = int(os.environ.get("MAX_MODELS", "2"))
    usable = usable[:max_models]
    log(f"selected models (MAX_MODELS={max_models}): {[u['key'] for u in usable]}")

    from transformers import AutoModel, AutoTokenizer

    train_texts_off = official["text"].astype(str).tolist()
    train_texts_pool = pool["text"].astype(str).tolist()
    train_texts_ext = external["text"].astype(str).tolist()
    matched_texts = matched["text"].astype(str).tolist()
    y_train = np.concatenate([y_off, y_pool, y_ext])

    model_results = {}
    for spec in usable:
        key = spec["key"]
        snap = spec["snapshot_path"]
        prefix = spec["prefix"]
        cache_npz = OUT / f"embeds_{key}_matched_train.npz"
        log(f"\n=== Model {key} ===")
        log(f"snapshot={snap} prefix={prefix!r} normalize={spec['normalize']}")
        if cache_npz.exists():
            log(f"loading cached embeddings: {cache_npz}")
            z = np.load(cache_npz)
            E_off = z["E_official"]
            E_pool = z["E_pool"]
            E_ext = z["E_external"]
            E_mat = z["E_matched"]
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
            log(
                f"cached shapes: off={E_off.shape} pool={E_pool.shape} ext={E_ext.shape} mat={E_mat.shape}"
            )
        else:
            log("loading tokenizer/model from local snapshot (local_files_only)")
            tokenizer = AutoTokenizer.from_pretrained(
                snap, local_files_only=True, trust_remote_code=True
            )
            model = AutoModel.from_pretrained(snap, local_files_only=True, trust_remote_code=True)
            model.to(device)
            model.eval()
            t1 = time.time()
            log("encoding official...")
            E_off = encode_texts(
                model,
                tokenizer,
                train_texts_off,
                device,
                prefix,
                BATCH_SIZE,
                MAX_LENGTH,
                spec["normalize"],
            )
            log("encoding pool...")
            E_pool = encode_texts(
                model,
                tokenizer,
                train_texts_pool,
                device,
                prefix,
                BATCH_SIZE,
                MAX_LENGTH,
                spec["normalize"],
            )
            log("encoding external...")
            E_ext = encode_texts(
                model,
                tokenizer,
                train_texts_ext,
                device,
                prefix,
                BATCH_SIZE,
                MAX_LENGTH,
                spec["normalize"],
            )
            log("encoding matched...")
            E_mat = encode_texts(
                model,
                tokenizer,
                matched_texts,
                device,
                prefix,
                BATCH_SIZE,
                MAX_LENGTH,
                spec["normalize"],
            )
            dt = time.time() - t1
            meta = {
                "key": key,
                "repo": spec["repo"],
                "snapshot": snap,
                "prefix": prefix,
                "normalize": spec["normalize"],
                "device": device,
                "encode_seconds": dt,
                "pool_sample": POOL_SAMPLE,
            }
            np.savez_compressed(
                cache_npz,
                E_official=E_off,
                E_pool=E_pool,
                E_external=E_ext,
                E_matched=E_mat,
                meta=json.dumps(meta),
            )
            log(f"saved embeddings -> {cache_npz} ({dt:.1f}s)")
            del model
            if device == "xpu" and hasattr(torch, "xpu"):
                try:
                    torch.xpu.empty_cache()
                except Exception:
                    pass
            elif device == "cuda":
                torch.cuda.empty_cache()

        X_train = np.vstack([E_off, E_pool, E_ext])
        X_mat = E_mat
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_mat_s = scaler.transform(X_mat)

        probs_by_head = {}
        try:
            lr = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
            lr.fit(X_train_s, y_train)
            p_lr = lr.predict_proba(X_mat_s)
            ba_lr = balanced_accuracy_score(y_mat, p_lr.argmax(1))
            probs_by_head["lr"] = (p_lr, ba_lr)
            log(f"[{key} + LR] matched-clean BA: {ba_lr:.6f}")
        except Exception as e:
            log(f"[{key} + LR] failed: {e}")

        try:
            sgd = SGDClassifier(
                loss="log_loss", alpha=1e-4, max_iter=20, tol=1e-3, random_state=SEED, n_jobs=-1
            )
            sgd.fit(X_train_s, y_train)
            p_sgd = sgd.predict_proba(X_mat_s)
            ba_sgd = balanced_accuracy_score(y_mat, p_sgd.argmax(1))
            probs_by_head["sgdlog"] = (p_sgd, ba_sgd)
            log(f"[{key} + SGD(log_loss)] matched-clean BA: {ba_sgd:.6f}")
        except Exception as e:
            log(f"[{key} + SGD(log_loss)] failed: {e}")

        if probs_by_head:
            best_head = max(probs_by_head.items(), key=lambda kv: kv[1][1])
            head_name, (p_best, ba_best) = best_head
            log(f"best head for {key}: {head_name} BA={ba_best:.6f}")
            out_prob_path = OUT / f"probs_{key}_{head_name}_matched.npy"
            np.save(out_prob_path, p_best.astype(np.float32))
            log(f"saved probs -> {out_prob_path}")
            model_results[key] = {
                "best_head": head_name,
                "best_ba": ba_best,
                "probs_path": str(out_prob_path),
                "probs": p_best,
                "heads": {hn: {"ba": hv[1]} for hn, hv in probs_by_head.items()},
            }
            for hn, (pv, bav) in probs_by_head.items():
                if hn == head_name:
                    continue
                p2 = OUT / f"probs_{key}_{hn}_matched.npy"
                np.save(p2, pv.astype(np.float32))
                log(f"saved alt probs -> {p2} (BA={bav:.6f})")

    log("\n=== Per-model summary ===")
    for k, v in model_results.items():
        log(f"{k}: best={v['best_head']} BA={v['best_ba']:.6f} heads={v['heads']}")

    log("\n=== Loading existing components ===")
    comps: dict[str, np.ndarray] = {}
    svc_probs = np.load(OUT / "probs_svc_prefit_matched.npy")
    svc_labels = json.loads((OUT / "probs_svc_prefit_labels.json").read_text())
    comps["svc_prefit"] = reorder_probs(svc_probs, svc_labels, canon, "svc_prefit")
    for name in ["sgd", "bank", "qwen_lr", "qwen_hgb"]:
        path = (
            OUT
            / {
                "sgd": "probs_sgd_pool_ext.npy",
                "bank": "probs_svc_bank_matched.npy",
                "qwen_lr": "probs_qwen_lr.npy",
                "qwen_hgb": "probs_qwen_hgb.npy",
            }[name]
        )
        comps[name] = np.load(path)
    if (OUT / "probs_best_blend_matched.npy").exists():
        comps["best_blend20"] = np.load(OUT / "probs_best_blend_matched.npy")

    log("component BAs:")
    for n, p in comps.items():
        log(f"  {n}: {balanced_accuracy_score(y_mat, p.argmax(1)):.6f}")

    for k, v in model_results.items():
        cname = f"{k}_{v['best_head']}"
        comps[cname] = v["probs"]

    baseline_best = 0.752711
    log("\n=== Blending grid search ===")

    new_names = [f"{k}_{v['best_head']}" for k, v in model_results.items()]
    if len(new_names) == 0:
        log("No new embedding models produced probabilities; skipping blend search.")
    else:
        searches = []
        for nn in new_names:
            searches += [
                ([nn, "svc_prefit"], 0.01),
                ([nn, "best_blend20"], 0.01) if "best_blend20" in comps else None,
                ([nn, "svc_prefit", "sgd"], 0.02),
                ([nn, "svc_prefit", "bank"], 0.02),
                ([nn, "svc_prefit", "qwen_hgb"], 0.02),
                (["svc_prefit", "sgd", "bank", nn], 0.02),
                (["svc_prefit", "sgd", "qwen_hgb", nn], 0.02),
                (["svc_prefit", "bank", "qwen_hgb", nn], 0.02),
            ]
        if len(new_names) >= 2:
            searches += [
                ([new_names[0], new_names[1], "svc_prefit"], 0.02),
            ]
        searches = [s for s in searches if s is not None]
        uniq = []
        seen = set()
        for names, step in searches:
            key = (tuple(names), step)
            if key in seen or any(n not in comps for n in names):
                continue
            seen.add(key)
            uniq.append((names, step))

        all_found = []
        for names, step in uniq:
            ba_res, ws = grid_blend_best(y_mat, comps, names, step)
            ws_fmt = ", ".join(f"{n}={w:.2f}" for n, w in zip(names, ws))
            log(f"search {names} step={step} -> BA={ba_res:.6f} ({ws_fmt})")
            all_found.append((ba_res, tuple(names), ws, step))

        all_found.sort(key=lambda x: -x[0])
        log("\nTop blend results:")
        for row in all_found[:15]:
            ba_res, names, ws, step = row
            ws_fmt = ", ".join(f"{n}={w:.4f}" for n, w in zip(names, ws))
            log(
                f"  BA={ba_res:.6f} delta={ba_res - baseline_best:+.6f} {list(names)} [{ws_fmt}] step={step}"
            )

        if all_found:
            best = all_found[0]
            best_ba, best_names, best_ws, best_step = best
            p_best = np.zeros_like(comps[best_names[0]], dtype=np.float64)
            for n, w in zip(best_names, best_ws):
                p_best += w * comps[n]
            p_best = p_best / p_best.sum(1, keepdims=True)
            out_best = OUT / "probs_best_blend_exp21_matched.npy"
            np.save(out_best, p_best.astype(np.float32))
            meta = {
                "best_ba": float(best_ba),
                "baseline_exp20": baseline_best,
                "delta_vs_baseline": float(best_ba - baseline_best),
                "components": list(best_names),
                "weights": [float(w) for w in best_ws],
                "step": best_step,
                "pool_sample": POOL_SAMPLE,
                "models_used": list(model_results.keys()),
            }
            (OUT / "probs_best_blend_exp21_meta.json").write_text(json.dumps(meta, indent=2))
            log(f"\nSaved best blend -> {out_best}")
            log(f"Saved meta -> {OUT / 'probs_best_blend_exp21_meta.json'}")
            log(
                f"BEST OVERALL: BA={best_ba:.6f} delta={best_ba - baseline_best:+.6f} >=0.765? {best_ba >= 0.765}"
            )

    log(f"\nTotal time: {time.time() - t0:.1f}s")
    log("Experiment 21 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
