# 45 — APEX artifacts audit (research/critic only)

Date: 2026-11-18 · Scope: `/tmp/kapex/full_apex_source.py`, `nbs/Name_That_LLM.ipynb`,
`nbs/kernel-metadata.json`, `assets/inputs/`, `~/.cache/huggingface/hub/`, `/tmp/kapex/`.
Method: `ls`/`du`/`grep`/`plocate` on paths only. No training, no download, no push, no proxy source, no secrets.

---

## Verdict (short)

**Zero heavy APEX component is reproducible with current assets.** What exists locally is (a) small
text/prefit artifacts from exps 12–40 (official train/test, `ntl_open_pool.parquet`, `nlm_matched_clean.parquet`,
external CSVs, `svc_prefit/readout.npz` + vocabs/idf, `prefit_198k_svc_bundle.joblib`) and (b) two
*base* LLM weight sets: `Qwen3-8B-Base` (17 G) and `Qwen3-Embedding-4B` (7.6 G), plus the local
`qwen3-embedding-0.6b` (1.2 G) and bge/e5 small/base/large. **No LoRA adapter, no fold trainables or
calibration JSON, no GGUF segments, no fused CUDA binary, no encoder weights, no atlas bundle, no
`ntl666` cache parts.** A base model without its matched adapters/heads is useless for this pipeline.

**Compute mismatch is absolute:** the apex is written for **2× Nvidia T4**, CUDA 13 runtime, a SHA-pinned
custom binary (`ntl-segrun`), and a 7.5–9 h budget; the local box is **1× Intel Arc iGPU** (28.5 G shared),
`torch 2.15.0+xpu`, `cuda=False`, no `nvidia-smi`/`xpu-smi`, 30 G host RAM (13 G available), 84 G free on
`/home` and 13 G on `/tmp`. Faithful reproduction is impossible without both asset acquisition and a CUDA port.

**Target caveat (decisive):** the apex self-reports **0.684** (≈0.696 expected on LB per project notes),
i.e. **below the 0.765 top-3 cutoff**. Even a perfect local reproduction would not satisfy the goal.
The honest local ceiling remains **0.480204** (exp40, 539-row prompt-disjoint holdout), 0.285 below target.

**Recommendation:** do not attempt local apex reproduction; do not push/submit (no green light). Keep
0.480204 as the defensible number and treat ≥0.765 as unreachable with current assets.

---

## 1. Component → required asset → dataset slug → local availability

Slugs are the exact `dataset_sources` / `model_sources` / `kernel_sources` entries in
`nbs/kernel-metadata.json`. `first()`/`model_dir()`/`adapter_dir()`/`meta_dir()` globs are the on-Kaggle
paths resolved in CELL 2 of `full_apex_source.py`.

| Component (apex weight) | Required asset(s) / glob in source | Exact slug in `kernel-metadata.json` | Local presence |
|---|---|---|---|
| **Native Q8 5-fold head — `native_share=0.40`, `native_cent=1`, also `group_sim=0.70`** | `ntl-native-q8-multidepth-fivefold-0679/manifest.json`, `fold{k}/trainables.safetensors`, `calibration/fold{k}.json`, `base/model.safetensors.index.json`; base = `model_dir('/qwen-3-embedding/','/8b/')`; code in `native_q8.py` (CELL 6–7) | Base: `model_sources: qwen-lm/qwen-3-embedding/Transformers/8b/1`. Fold bundle folder name matches **no** listed dataset slug exactly — plausibly packed in `dhruvtibarewal/nlm-enc-v5` or `nuridudak/ntl-two-stage-encoders` / `nishantdahal/ntl-two-stage-lora`; **unverifiable locally**. | **ABSENT.** `plocate 'ntl-native-q8'` → 0 hits. Substitutes only: `Qwen3-Embedding-4B` 7.6 G in HF cache (wrong size), `assets/models/qwen3-embedding-0.6b/` 1.2 G. Neither has fold trainables/calibration nor the 8B base. |
| **LoRA bank — `w` 3.0 / 2.0 / 1.0 / 2.5 / 1.0** (`q14v5`, `q8v5`, `ll8v5`, `n14b_clean`, `q25_14`) | `q8v5_f{0..4}`+`q8v5`, `q14v5_f{0..4}`+`q14v5`, `ll8v5_f{0..4}`+`ll8v5` (`heads.pt`); `lora_qwen3_14b/meta.json`, `lora_qwen25_14b/meta.json`; `ntl-q14-lora/heads.safetensors`, `ntl-q14-lora-v4/heads.safetensors`; bases Qwen3-14B, Qwen3-8B-base, Llama-3.1-8B, Qwen2.5-14B | `dhruvtibarewal/nlm-l24-adapters`, `dhruvtibarewal/nlm-l24-adapters-v5` (V5 adapters + N14B/Q25 meta); `nuridudak/ntl-q14-lora`, `nuridudak/ntl-q14-lora-v4` (OQ4 0.72 blend); `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`; kernel sources `lucasboesen/name-that-llm-train-lora24-s7`, `vnton37nguyn/ntl-train-lora-qwen25-instyle`, `nishantdahal/ntl-two-stage-lora`; bases from `model_sources` (`qwen-lm/qwen-3/...14b-base`, `...8b-base`, `alexchilton/llama-3-1-8b-base`, `qwen-lm/qwen2.5/...14b`) | **ADAPTERS ABSENT** (`plocate q8v5/q14v5/lora_qwen3_14b` → 0). Bases: only `Qwen3-8B-Base` 17 G present; **Qwen3-14B, Qwen2.5-14B, Llama-3.1-8B absent** (Qwen3-8B / Qwen3-4B / Qwen2.5-7B HF dirs are ~28 K metadata only, no weights). |
| **GSQ-27B deep calibrator — `gsq_share=0.03`** | `ntl666-cache-parts.json` → join parts → `ntl666-prefit.zip` (190,588 rows, v13); `gsq3-base/qwen38-27b-gsq3/config.json`; `gsq120k-trained/gsq120k-inference/gsq/final.safetensors`; `qwen38-offline-linux/*.whl` (≥6); code CELL 17–19 | Provider slug for `ntl666-*` is **not resolvable locally** from the 26 listed slugs (no folder-name match); base `qwen-3.8-27b` absent from `model_sources`. | **ABSENT.** `plocate ntl666` → 0, `qwen38-27b` → 0. Local `assets/inputs/svc_prefit/` is a *different* prefit pool; `pool_v4n.parquet` missing from its zip (documented leakage in AGENTS). |
| **GLM-5.3 / Flash likelihood (V1)** | SHA-pinned `ntl-bin/ntl-segrun` + `lib/libcublasLt.so.13` (CUDA 13); 6× `flash_iq3xxs-seg*-of-06-*.gguf`, 19× `glm53_iq3xxs-seg*-of-19-*.gguf`; `V1_PAYLOAD` (embedded tar of scripts); cost 0.0225/0.0442 s per token-row | `jamesliebel/glm53-iq3xxs-segs-a-mirror`, `jamesliebel/glm53-iq3xxs-segs-b-mirror` (19 segs), `jamesliebel/glm53-flash-iq3xxs-segs-mirror` (6 segs); binary from kernel source `estopadilla/ntl-glm-likelihood-train` | **ABSENT.** `plocate glm53 / flash_iq3xxs / ntl-segrun` → 0. Custom CUDA binary cannot run on XPU at all. |
| **Atlas** | `atlas_bundle.json`, `atlas_head.json`, `atlas_head_meanlp.json`, Qwen3-8B base; `atlas_infer.py` (CELL 4) | `josephadamski91/ntl-atlas-qwen3-8b-v1` (dataset_sources) | **ABSENT** — and **disable/inactive**: final `infer.py` cmd (CELL 28) passes no `--atlas_*`, defaults are `atlas_mode=off`, `atlas_dir=''`. 45 code mentions but zero runtime contribution. Not a lever. |
| **Comp stack — `comp_w=0.15`** | `deberta_v3_large/meta.json`; 5-fold `ultrabert-380m-ntl`; electra-large-discriminator; desklib-detector; `tokattn_deb` ckpt (`NTL_DROP_Q35=1` drops only `tokattn_q35`); LoRA24 heads/seed7/claude, LoRA20 instyle; Qwen3-8B / Qwen2.5-7B / Qwen3-4B / GLM4-9B encoders | `pjmathematician/ultrabert-380m-ntl`; `dhruvtibarewal/nlm-enc-v5`; kernel sources `lucasboesen/name-that-llm-extract-encoders2`, `-electra-large-weights`, `-desklib-weights`, `-train-tokattn`, `-train-tokattn2`; heads via `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`, `nishantdahal/ntl-train-lora-qwen25-instyle`, `lucasboesen/name-that-llm-train-lora24-s7` | **ABSENT** (only unrelated `transformers/models/electra|ultrabert` source files in venvs, no weights). |
| **OLMo2 assets** | none — **0 occurrences** in active apex source | `lightningv08/ntl-olmo2-native24-final-inference-assets` (listed but dormant) | **ABSENT; unused.** Do not spend effort here. |
| **Qwen3.5-9B / tokattn_q35** | dropped at runtime (`NTL_DROP_Q35=1`) | `bbucxi/qwen35-9b-safetensors` (listed but dormant) | **ABSENT; unused.** |
| **Data (not heavy, already local)** | `ntl_open_pool.parquet`, `nlm_matched_clean.parquet`, external CSVs | `crtproduction/name-that-llm-open-pool`, `dhruvtibarewal/nlm-matched-clean`, `seyitkaangunes/ntl-extra-api-passages`, `abdullah1afify/ntl-generations`, `dophuchung/ntl-proxy-generations`, `prvsiyan/prvsiyans-extended-name-that-llm-dataset` | **PRESENT** in `assets/inputs/` (108 M / 11 M / 45 M). Note: these carry the documented 71 % duplicate contamination vs matched-clean. |

Local footprint recap: `assets/inputs/` ≈ 2.5 G total; HF blobs 14 G (dominated by Qwen3-8B-Base 17 G
and Qwen3-Embedding-4B 7.6 G); `/tmp/kapex/` contains only the two source files (234 K notebook + 214 K `.py`).

---

## 2. Highest-leverage single component

**`native_share = 0.40` — the Qwen3-Embedding-8B multidepth 5-fold calibrated head** is the single
most plausible lever *on paper*:

- CELL 26 calls it the "Optimal SOTA sweet spot" and CELL 28 feeds `--native_share 0.40 --native_cent 1`;
  the intro table labels it **40 % Share**, vs **15 %** for the comp stack (`--comp_w 0.15`) and **3 %**
  for GSQ (`--gsq_share 0.03`). It also supplies `group_embed_base/assets` with `--group_sim 0.70`,
  so it influences grouping twice.
- `native_q8.py` (CELL 6–7) averages 5 folds of calibrated log-probs with per-row `share = 0.40 * finite`,
  then re-softmaxes against the LoRA-bank log-probs. It is the only component that *overrides* the
  LoRA-bank decision mass rather than adding a logit term.
- The LoRA multipliers 3.0/2.0/1.0/2.5/1.0 (CELL 28 `MODELS`) are normalized *within* the LoRA bank;
  they do not give any one LoRA 40 % of the final decision. Aggregate LoRA complexity is far higher
  (5 base models + ~20 adapters), so it is a weaker single-component bet.

**Skepticism (must be stated):** 40 % of a bank whose own honest BA is ~0.48 is not automatically 0.76.
Our only measured Qwen3-embedding signal is the **0.6B at BA 0.3149** (exp16) — scaling to 8B with 5
calibrated folds is unmeasured locally. And the apex's own headline is 0.684, so even faithful
reproduction lands **~0.08 below the target**. There is no evidence in the source that native Q8 alone
closes that gap; it is a blend term inside a pipeline whose ceiling is below 0.765.

---

## 3. Local feasibility estimate (skeptical)

| Item | Need (apex) | Local reality | Verdict |
|---|---|---|---|
| Devices | 2× T4, CUDA 12.8 toolkit + CUDA 13 `lib` for `ntl-segrun`; `NTL_PIPE_WORKERS=1`, dual-GPU pipelining | 1× Intel Arc, 28.5 G shared, `torch+xpu`, no CUDA binaries | **Hard blocker** for GSQ/GLM/native LoRA code as written |
| Qwen3-Embedding-8B | ~16 G bf16 + activations + 5-fold heads | 7.6 G 4B + 1.2 G 0.6B only | **Wrong model; blocked** |
| LoRA bases | 14B + 14B + 8B + 8B ≈ 76 G bf16, plus ~20 adapters | 17 G 8B-base only; host 13 G available, disk 84 G | **Does not fit / absent** |
| GGUF GLM likelihood | 25 segments + custom binary, 0.0225–0.0442 s/token-row | none | **Impossible** |
| Runtime | `RUN_LIMIT_S=7.5 h` for S10 (~6.2 h at 4 k rows), V1 deadline 8.8 h of 9 h | single iGPU: 8B embed over 4 k rows × windows × 5 folds = many hours; 14B infeasible | **Not viable** |
| Disk | base weights 76 G + adapters/GGUF/cache ≫ 100 G | 84 G `/home`, 13 G `/tmp` | **Insufficient** |

A 4 k-row inference + 539-row holdout eval is **not doable** under these constraints, even if the assets
were handed over: the code paths are CUDA-specific (`device="cuda"`, split device maps, bitsandbytes wheels,
GGUF segments, SHA-pinned ELF), and there is no GPU pair.

---

## 4. Ranked plan (top 2) — and the honest answer

**Nothing is reproducible with current assets. Ranked steps below are conditional, not executable now.**

### Rank 1 — Native Q8 5-fold (`native_share 0.40`)
1. Prerequisite (blocked): obtain `qwen-lm/qwen-3-embedding/Transformers/8b/1` **and** the fold bundle
   containing `ntl-native-q8-multidepth-fivefold-0679/{manifest.json,fold{0..4}/trainables.safetensors,calibration/fold{0..4}.json,base/...}`
   — i.e. identify the real Kaggle provider slug (not resolvable from `kernel-metadata.json` alone).
2. Extract `native_q8.py` (CELL 6–7 of `/tmp/kapex/full_apex_source.py`) into `tmp/46_native_q8_eval/`;
   run its scorer **only** as a member on the 539-row holdout, with every calibration state fitted on
   fit-prompt rows + decontaminated open_pool/external **only**.
3. Zero-leakage protocol (reuse `tmp/38_honest_holdout_readout.py` verbatim): `SEED=42`,
   `rng = np.random.default_rng(42); pp = rng.permutation(np.unique(prompt_id)); hold_set = pp[:30]`
   (539 rows), `fit_set = pp[30:]` (120 prompts). Drop every train text that is an exact or
   whitespace-normalized duplicate of an official **holdout** text or of any `matched_clean` text.
   Never use `svc_prefit/` or `svc_bank/` (prefit on all 2699). Score holdout **once**, report
   `balanced_accuracy_score`; do not tune on it. Baseline: `uv run python tmp/38_honest_holdout_readout.py`
   (0.446679). Then test whether adding the native member with apex share 0.40 lifts it.
   `uv run python tmp/33_leakfree_official_eval.py` gives the independent 0.454662 baseline.
4. Expected: **cannot run locally** (no 8B model, no fold weights, no CUDA/T4). Blocked on asset
   download + compute + explicit green light.

### Rank 2 — LoRA bank `q14v5` (w 3.0) / `q8v5` (w 2.0)
1. Prerequisite (blocked): Qwen3-14B-base (~28 G), the 6× `q14v5`/`q8v5` adapter folders (`heads.pt`),
   `lora_qwen3_14b/meta.json`, and the OQ4/N14B heads — none present. Qwen3-8B-Base is present but has
   no adapters, so it cannot be scored alone.
2. Reuse the same 42-seed prompt-disjoint holdout and decontamination as Rank 1; fit only on fit prompts,
   score holdout once. Note the apex LoRA heads were trained on Kaggle datasets whose training rows may
   overlap official prompts — verify, or the number is an upper bound (same failure mode as exps 13/25).
3. Expected: **cannot run locally** (14B does not fit 28.5 G shared with activations; adapters absent;
   CUDA-only multidepth extraction code).

### Not worth ranking
- **GSQ (3 %)** and **GLM V1 likelihood**: zero assets locally, custom CUDA binary, tiny weights — worst effort/benefit.
- **Comp stack (15 %)**: 8+ encoder/checkpoint sets absent; needs a full Kaggle asset tree.
- **Atlas / OLMo2 / Qwen3.5**: inactive in the final pipeline — ignore.

---

## Bottom line

With current assets: **0 of 7 heavy components reproducible; 0 credible path from 0.48 to 0.765.**
The apex itself (0.684) is below the target, so it is not a solution to the goal even if fully restored.
Any next move requires (i) KπX's explicit green light to download Kaggle datasets and/or push, and
(ii) a CUDA machine (Kaggle T4×2). Until then, preserve the honest 0.480204 result and do not submit.
