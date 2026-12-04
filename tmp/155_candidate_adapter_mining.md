# 155 — Public 14B-class adapter/readout mining (research only, 2026-11-20)

**Goal:** find ONE orthogonal 14B+ signal worth +0.02 on the k=2 cross-fit gate (0.743655 → 0.765).
**Method:** `exa`/`web` CLI search + `kaggle datasets files/download -f` (tiny meta/config files only),
no GPU job, no large download, no submit/push. Only `meta.json` / `adapter_config.json` / `heads.pt`
(6.2 MB, to inspect tensor keys) / small JSON/code were read. `websearch` tool was HTTP 402 → shell CLIs used.

## Verified reference (already in gate)
`zhuyu2/name-that-llm-ts-lora` — https://www.kaggle.com/datasets/zhuyu2/name-that-llm-ts-lora
- Files: `ts14b_f0..f4/{adapter/,heads.safetensors,meta.json}` (+ 8B `ts8b_f*`), adapter 173 MB each.
- `meta.json`: `base=Qwen/Qwen3-14B-Base`, `keep=27`, `layers=[2,4,6,8,12,16,20,24]`,
  `max_len=447`, `r=16/alpha=32`, `mode="fold"`, `fold=0..4`. **Explicit fold metadata.**
- Guard PASS (exp148/149): outer0 0.6957 / corr 0.746 / gain +0.0248; gate 0.7305→0.7437 (w_ts=0.45).
- Note: pooled layers differ from most other 14B artifacts below (`...9,13,17,22,27`), so those are
  a genuinely different feature space — good for orthogonality if they pass the guard.

## Candidates ranked by plausibility of passing the guard

### 🥇 1. `lightningv08/ntl-oof-q35-heads` (OOF bundle, mirrored inside
`lightningv08/ntl-olmo2-native24-final-inference-assets`)
- URL: https://www.kaggle.com/datasets/lightningv08/ntl-oof-q35-heads
  Mirror: https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets
  (files under `name-that-llm-artifacts/ntl-oof-q35-heads/`)
- Author: lightningv08 · mirror 91 GB, original bundle ~132 MB · Apache 2.0 · updated 2026-11-07.
- Key files: `oof_predictions.npz` (44 MB), `fold_plan.json` (712 KB), `qwen14_heads.joblib` (11 MB),
  `qwen14_routes.json`, `bundle_manifest.json`, `nested_report.json`, `frozen_feature_manifest.json`,
  `oof_blend.py`, `oof_plan.py`, `q35_extract.py`, `oof_dense.py`.
- Config: `frozen_feature_manifest.json` → qwen14 layers `[4,6,8,24]`, std `[6,8,24]`, `max_length=512`,
  `train_rows=2699`, `feature_source="frozen backbones; fitted heads excluded"`. `qwen14_routes.json`
  defines **center** (L4/L6/L8/L24, C=0.002), **center_joint**, plain, project, std variants.
- **Fold structure: real and documented.** `oof_plan.py`: `GroupKFold(5, shuffle=True,
  random_state=20261015)` outer + `GroupKFold(3, shuffle=True, random_state=20261030+outer)` inner
  on `prompt_id`; asserts no prompt overlap; weights fit only on inner OOF of the outer-fit split.
  `fold_plan.json` holds exact fit/valid row indices and ids. `bundle_manifest.json` pins
  `train_sha256=40a22ce8…` (same train.csv hash as our repo).
- Centered readout: YES (`qwen14_center`, `qwen14_center_joint` in `oof_predictions.npz`).
- Leakage: best evidence of all candidates — features from **frozen** backbones (no LoRA trained on
  official rows), heads fitted fold-locally. Caveat: author's own limitation note says
  "Competition training data have been reused in prior model research" → still run our F1/F2/F3.
- Strength: author reports nested blend BA 0.475 (k=1), 0.541 (k=3), 0.572 (k=6); per-component
  BA not published. `rudrabhaskar`'s earlier version of the same family gives qwen14_center
  0.4667, qwen14_center_joint 0.4716 standalone — modest but orthogonal to TS14B.
- **Action:** `oof_predictions.npz` (44 MB) → align `ids` to our `train.csv`, check the 539 outer0
  rows are in a fold whose head never saw them, then feed `qwen14_center` into `guarded_accept()`.
  `F1 outer0 > 0.75 ⇒ reject immediately` (lesson from exp143).

### 🥈 2. `dhruvtibarewal/nlm-l24-adapters-v5` — `q14v5_f0..f4`
- URL: https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5
- Author: Dhruv Tibarewal · 2.32 GB (54 files) · MIT · updated 2026-10-25.
- Files: `q14v5/adapter/{adapter_config.json,adapter_model.safetensors}` +
  `q14v5/heads.pt` (6.23 MB) and same for `q14v5_f0 … q14v5_f4`; sibling `ll8v5_f*`, `q8v5_f*`.
- Config (verified from files): `base_model_name_or_path=Qwen/Qwen3-14B-Base`, `r=16`,
  `lora_alpha=32`, `lora_dropout=0.05`, targets q/k/v/o/gate/up/down (all 7 projections).
  Lightning's mirror metadata (`gsq120k-trained/.../gaussian/q14v5/metadata.json`) records
  `keep=27, layers=[2,4,6,8,12,16,20,24], max_len=384, twin=0.35, gauss=0.7`.
- **Centered readout: CONFIRMED** by loading `q14v5_f0/heads.pt`: `norms.0..7.*` (5120-d),
  `plain.weight (18,40960)`, `centered.weight (18,40960)` (+ biases) — exactly the TS14B feature shape.
- **Fold structure: UNVERIFIED.** Dataset card says only "self trained adapters made public";
  **no meta.json, no manifest, no fold-plan, no OOF**. Folder names `_f0..f4` are the sole evidence.
- ⚠️ **Contamination risk HIGH:** the sibling `ll8v5_f*` family from this exact dataset was tested
  (exp143) and scored **0.8200 on our 539 outer0 rows** vs leak-free reference 0.4838 — adapters had
  seen evaluation rows despite the `_f*` names. exp119's 20-row held_out matrix was noisy/wrong.
  exp150/151 also showed plain readouts of folded adapters leak (TS14B plain 0.8163).
  **Only the `centered` readout is admissible — and F1 must be checked before any gain calculation.**
- Rank #2 because the centered weights are present and the pooled-space is different from TS14B;
  rank below #1 because fold provenance is absent.

### 🥉 3. `rudrabhaskar/name-that-llm-qwen-fusion-heads` — `qwen14_center`
- URL: https://www.kaggle.com/datasets/rudrabhaskar/name-that-llm-qwen-fusion-heads
- Author: Rudra Bhaskar · 92 MB · Apache 2.0 · updated 2026-10-15.
- Files: `qwen_heads.joblib` (68 MB), `qwen14_fusion_selection.json`, `qwen8_fusion_selection.json`,
  `fusion_manifest.json`, `training_source/{qwen14_features.py,qwen14_heads.py,qwen_fusion_runtime.py,…}`.
- Config from source: **base Qwen3-14B (frozen, no LoRA)**, `LAYERS=(2,4,6,8,10,12,16,24,32,40)`,
  `STD_LAYERS=(6,8,24)`, `max_length=512`, 2×T4 fp16; readouts plain / center / project / joint.
- Centered readout: YES (`qwen14_center`, `qwen14_center_joint`, `qwen14_hierarchy_joint`).
- Fold structure: OOF crossfit, but author's own limitation: "base OOF reused across meta folds,
  not fully nested" → weaker guard evidence than #1. Features from frozen base model ⇒ unlikely
  to leak at adapter level; heads fitted on OOF folds.
- Reported component BA: qwen14_center **0.4667**, qwen14_center_joint 0.4716,
  qwen14_project 0.4556; crossfit selection 0.5327. Under 0.765 alone, but a diverse 14B
  centered signal from a different layer set (incl. late layers 32/40) and a different backbone
  (base, no LoRA) → plausible +0.01…+0.02 orthogonal contribution.

## Other candidates (lower / flagged)

| Dataset | URL | Verdict |
|---|---|---|
| `dhruvtibarewal/nlm-l24-adapters` (`ts_q3b14_f0..f4`) | https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters | Same family/age as #2, older version (v7, 3.73 GB). `heads.pt` confirmed `centered.weight (18,40960)`; `adapter_config.json`: Qwen3-14B-Base r16/alpha32. No fold meta/OOF. Same contamination risk. Has extra `heads/q3_32b4x.npz` (1.23 MB, arrays `mu,sd,W(20480,18),b` — 32B Gaussian-style head, **no 32B adapter in dataset**). |
| `dhruvtibarewal/nlm-q25-v5` (`q25_14v5_f0..f4`) | https://www.kaggle.com/datasets/dhruvtibarewal/nlm-q25-v5 | Qwen2.5-14B fold-named adapters, `heads.pt` 6.23 MB (same size as confirmed centered heads) → likely centered readout. No fold meta → same risk as #2. Different base family = higher orthogonality IF it passes F1. |
| `kokatrn/ntl-qwen3-14b-stage2-weights` | https://www.kaggle.com/datasets/kokatrn/ntl-qwen3-14b-stage2-weights | 5 × `fold{0..4}_trainables.safetensors` (180 MB each), updated 2026-11-13. **`trainables` may include heads/LayerNorms**, but no meta and no readout file names; tensor names unknown without a 180 MB download. Only investigate after #1–#3. |
| `prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters` | https://www.kaggle.com/datasets/prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters | **8B**, but the cleanest fold provenance found: `adapters/MANIFEST.json` (kind=cv/full/pre, fold, seed), `folds_v1.json` (sealed_prompts + primary fold prompt lists), `oof/oof_probs__s0/s1/seedavg.npy`, `q8b_L24_ctr/fold{0..4}/meta.json` with `ctr=true, ctr_triples_per_step=6`, pool layers `[2,4,6,8,12,16,20,24]`. Good backup if 14B routes fail; 8B likely correlated with existing signals. |
| `nuridudak/ntl-q14-lora`, `…v4`, `…v5d-aug` | https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora · /ntl-q14-lora-v4 · /ntl-q14-lora-v5d-aug | ⚠️ **CONTAMINATED.** `meta.json` v1/v4 explicitly: "stage 2 full official train, 2 epochs" (300 steps); v5d single adapter, no fold info. Claimed OOF 0.6265/0.6361 belongs to adapters not shipped. Heads 6.23 MB (likely centered) but adapter saw outer0 → reject. |
| `nishantdahal/ntl-two-stage-lora` `lora14b_v1`, `nishantdahal/ntl-handwriting-blend` `lora_qwen3_14b`, `swaroopmeher/ntl-nishant-p2-qwen3-14b`, `arnabkarmakar/ntl-q14-arnab` | https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora · /ntl-handwriting-blend · /swaroopmeher/ntl-nishant-p2-qwen3-14b · /arnabkarmakar/ntl-q14-arnab | ⚠️ **CONTAMINATED.** All single 14B fits with `train_info.steps=300` on all 2699 official rows. Nested-layer config `keep=27, layers=[2,4,6,9,13,17,22,27], max_len=447`. `swaroopmeher` **plain** readout already failed guard at 0.8182 (this session); centered readout does not cure an adapter trained on outer0. |
| `lightningv08/…/gaussian/q14v5/parameters.npz` | mirror above | ⚠️ **CONTAMINATED.** `metadata.json`: `source="nlm-v27-final-adapter-train-only"`, `official_rows=2699`, adapter chain includes the **full** `q14v5` fit. In-sample on outer0. |
| `lightningv08/…/gsq3-base/qwen38-27b-gsq3` (Qwen3.8-27B NF4) | mirror above | ⚠️ **CONTAMINATED for local proxy.** README: adapter trains layers 56–63, trained on 28,390 external + **two official-data epochs**, "Final weights use all official training rows and are NOT out-of-fold weights." Only >14B backbone found, but unusable as leak-free signal unless fold-held-out weights appear. |
| `shadowes/ntl-oof-restore`, `ll8v5_f*` (dhruv v5), TS14B plain, swaroopmeher plain | — | Already rejected: outer0 0.931 / 0.820 / 0.8163 / 0.8182. Do not re-test. |
| `abh001/ntl-frozen-lm-features-train` | https://www.kaggle.com/datasets/abh001/ntl-frozen-lm-features-train | Frozen features but only 1.7B/4B/8B — no 14B. |
| HF `yauwes/name-that-llm-sota-artifacts`, `loeclos/name-that-llm` | https://huggingface.co/datasets/yauwes/name-that-llm-sota-artifacts | Handover doc / plain competition data, no 14B fold adapters. Doc mentions M15–M17 (Qwen3-14B LoRA24 centered/Gaussian) but artifacts are not in the repo. |
| `lightningv08/name-that-llm-artifacts` | https://www.kaggle.com/datasets/lightningv08/name-that-llm-artifacts | File listing returned **403** (restricted mirror); the 0.683 notebook claims a "Five-Fold Embeddings + Qwen3.8-27B LoRA" using it. Worth a manual check by KπX if local routes stall. |

## Guard protocol reminder for whichever candidate is tested
1. Align by `id` to `train.csv`; identify the exact 539 outer0 rows.
2. **F1:** accuracy on outer0 must be `< 0.75` (leak-free reference 0.4838) — reject BEFORE reading the gain (exp143 failure mode).
3. **F2:** correlation to active gate `< 0.88`; **F3:** cross-fit gain `> +0.005`.
4. Re-test every readout separately: `centered` may pass where `plain` fails (TS14B case), and vice versa.

## Bottom line
The only candidate with **documented, auditable fold exclusion + a centered 14B readout** is #1
(`lightningv08/ntl-oof-q35-heads`, nested GroupKFold, `qwen14_center` OOF). #2 (`q14v5_f*`) has the
right tensor shape but zero fold metadata and a contaminated sibling family — treat as high-risk.
#3 (`rudrabhaskar` frozen-base centered heads) is leak-safe by construction but reports only ~0.47
standalone. No >14B fold-held-out candidate was found; all 27B artifacts found are final fits on all
official rows.
