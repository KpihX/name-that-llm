# LoRA-head datasets — recovery report (2026-12-09, ~23:40 CET)

Night task: recover public Kaggle datasets with precomputed Qwen3-8B LoRA
features + readouts, inventory them, and rebuild (2699, 18) OOF logits on CPU.
Read/download only. Nothing submitted, repo clone untouched, no GPU used.

Class order used everywhere (CLASSES): claude-fable-5, claude-opus-4-6,
claude-opus-4-8, claude-opus-5, claude-sonnet-5, gemini-3.1-pro-preview,
gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash, glm-5.3, glm-5.3-flash,
gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, kimi-k3,
qwen3.8-max. Every `readouts.npz` / `classes.json` checked so far already
stores classes in exactly this order (verified, not assumed).

Sanity metric throughout: plain argmax balanced accuracy. For full-coverage
OOFs, also a grouped-5-fold (GroupKFold by `prompt_id`) argmax BA — a
resampling sanity check on the fixed OOF matrix, not a refit. No Hungarian
numbers are used as proof of anything here (per repo AGENTS.md, k=18
Hungarian is an in-sample artifact).

## 1. Datasets found (Kaggle API, `custom.kaggle`)

| ref | size | updated | contents relevant here |
|---|---|---|---|
| `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` | 294,700,686 B (~282 MB) | 2026-10-16 | fold0 + final adapters; `fold0/validation_features.npz` (539 rows), `fold0/readouts.npz`, `final/readouts.npz` |
| `zbigniewkirchner/ntl-qwen3-8b-lora-instyle` | 186,474,957 B (~178 MB) | 2026-10-19 | same layout; `fold0/validation_features.npz` (539 rows), `fold0/readouts.npz` |
| `swaroopmeher/ntl-public-heads` | 2,297,632,322 B (~2.15 GB) | 2026-10-21 | bundle (163 files): lora24-fivefold (outer0–4), lora24-s7 (job_0–4), qwen25-instyle (job_0–2), tokattn ×3, copies of claude-head + two-stage-lora |
| `dariushafshar/ntl-oof-logits-one-public-lora24-run` | 200,910 B | 2026-10-22 | (2699, 18) plain-head OOF logits + `classes.json` + `train_row_alignment.txt` (sha256 `4bd8228c…`) |
| `utkarshkviim/ntl-lora-v3-qwen3-artifacts` | 226,009,924 B (~216 MB) | 2026-11-01 | two-stage Qwen3-8B: `lora_oof_logits.npy` (2699, 18), `folds.npy`, stage2 valid logits/idx |
| `nishantdahal/ntl-two-stage-lora` | ~318 MB | — | adapters only, no precomputed features → skipped |
| `prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters` | ~1.35 GB | 2026-10-26 | adapters only, no precomputed features → skipped |
| `prvsiyan/ntl-public-in-style-pool-v1` | ~18 MB | — | text pool only → skipped |
| `swaroopmeher/ntl-nishant-p2-qwen3-14b` | ~167 MB | 2026-10-24 | adapter + heads only, no validation features → skipped |
| `kirilltym/ntl-spectral-style-heads-paired-4404` | ~34 MB | — | readout banks (joblib), no LoRA features → skipped |
| `nuridudak/ntl-two-stage-encoders` | ~1.46 GB | 2026-10-23 | ModernBERT/DeBERTa encoders, not LoRA features → skipped |

Notes:
- `halley1812` as an author/search term returns nothing on Kaggle datasets.
  The "halley" features in the repo (GLM-4-9B) are a different backbone and
  are not in any of these datasets.
- The Kaggle API per-file endpoint is `datasets/download/<owner>/<slug>?file_name=<path>`.
  The path form `datasets/download/<owner>/<slug>/<file>` 404s — that cost one
  failed batch; the `?file_name=` form works for all 48 files.
- Total downloaded: **756 MB** into `resources/lora-heads/` (cap was ~2 GB).
  Adapters (`adapter_model.safetensors`, ~116 MB each) and tokenizers were
  deliberately NOT downloaded — only `validation_features.npz` /
  `valid_features.npz`, `readouts.npz`, and OOF `.npz`/`.npy` files.

## 2. Downloads — `resources/lora-heads/`

- `claude-head/fold0/validation_features.npz` (65.9 MB) + `fold0/readouts.npz` (5.0 MB) + `final_readouts.npz` (5.0 MB, reference only — final adapter is trained on all 2699 rows, so its readout is NOT fold-held and must not be used as OOF)
- `instyle/fold0/validation_features.npz` (65.8 MB) + `fold0/readouts.npz` (5.0 MB)
- `lora24-fivefold/outer{0..4}/validation_features.npz` (66.0 MB each) + `readouts.npz` (4.4 MB each) + `lora24_oof.npz` (6.7 MB)
- `lora24-s7/job_{0..4}/valid_features.npz` (33.0 MB each) + `readouts.npz` (4.4 MB each)
- `qwen25-instyle/job_{0..2}/valid_features.npz` (28.9 MB each) + `readouts.npz` (3.8 MB each)
- `tokattn/{tokattn_oof, tokattn_debl23_oof, tokattn_q8l22_oof}.npz` (259 KB each)
- `dariush-oof/` — 4 files (logits, classes.json, alignment txt, fold array)
- `utkarsh-two-stage/` — `lora_oof_logits.npy`, `folds.npy`, `blend.json`, `cfg.json`, `stage1_train_logits.npy`, `stage2_{0..3}_{valid_logits,valid_idx}.npy`

## 3. Inventory (per file)

### claude-head — `fold0/validation_features.npz`
- keys: `ids` object (539,), `features` float32 (539, 32768)
- `readouts.npz` keys: `classes` <U22 (18,), `claude_classes` <U15 (5,),
  `plain_coef` (18, 32768), `plain_intercept` (18,), `center_coef` (18, 32768),
  `center_intercept` (18,), `claude_coef` (5, 32768), `claude_intercept` (5,),
  `pool_layers` int64 (8,) — 8 layer mean-pools × 4096, `steps`, `total`
- `classes` == CLASSES order: yes. `center_coef`: yes.
- Coverage: **539/2699 train ids, 0 unknown, 30 prompts** (single fold only).

### instyle — `fold0/validation_features.npz`
- Same shapes/keys as claude-head: `features` float32 (539, 32768),
  `plain_coef`/`center_coef` (18, 32768), `classes` == CLASSES order.
- Coverage: **539/2699 train ids, 0 unknown, 30 prompts** (single fold only).

### lora24-fivefold — `outer{k}/validation_features.npz`, k=0..4
- Each: `ids` object (~539–540,), `features` float32 (n, 32768);
  `readouts.npz` same key set as above, `classes` == CLASSES, `center_coef`: yes.
- Coverage per outer: 539/540/540/540/540 rows, 30 prompts each, 0 unknown ids.
- The 5 outers are **pairwise disjoint** (0 overlap) and together cover
  **2699/2699** train rows.
- **Key identity: claude-head `fold0` ids == fivefold `outer0` ids (539/539).**
  The strong claude-head center readout (0.6378) and the fivefold outer0
  center readout (0.6045) are scored on the exact same 539 rows.
- `lora24_oof.npz` (precomputed bundle OOF): keys `ids` <U12 (2699,) in exact
  train order, `labels` == CLASSES, `y` (2699,) matching train labels,
  `groups` == prompt_id; `plain`/`center`/`half`/`mixture_0.05`/`mixture_0.1`/
  `mixture_0.2` each float64 **(3, 2699, 18)** — 3 variants per readout type.

### lora24-s7 — `job_{k}/valid_features.npz`, k=0..4
- Each: `ids` object (~539–540,), `features` **float16** (n, 32768);
  `readouts.npz` same key set, `classes` == CLASSES, `center_coef`: yes.
- Coverage per job: 540/539/540/540/540 rows, 30 prompts each, 0 unknown ids.
- The 5 jobs are **pairwise disjoint** and together cover **2699/2699**.
- Different split from fivefold: outer-vs-job overlaps range 54–162 rows
  (same pattern the repo recorded in exp74).
- Dariush's OOF logits are byte-identical in effect to the s7 plain OOF
  (same argmax BA 0.480442 and same per-fold BAs) — same run.

### qwen25-instyle — `job_{k}/valid_features.npz`, k=0..2
- Each: `ids` object (~539–540,), `features` **float16** (n, **28672**)
  — 7 layers × 4096, a different feature space from the 32768-d Qwen3-8B heads.
  `readouts.npz` same key set, `classes` == CLASSES, `center_coef`: yes.
- Coverage per job: 540/539/540 rows, 30 prompts each. **Union: 1619/2699
  (60.0%) — partial. No full OOF produced (nothing fabricated).**
  Missing: job_3 and job_4 do not exist in the dataset (only 3 jobs published).
  Union overlaps fivefold outer0 by 413 rows and claude-head fold0 by 413.

### tokattn ×3 — `tokattn_oof.npz` etc.
- Keys: `ids` object (2699,) in exact train order, `probs` float32 (2699, 18),
  `classes` <U22 (18,) == CLASSES, `fold` int64 (2699,) with 5 folds of
  539–540 rows. Already OOF probabilities, no readout to apply.

### dariush-oof — `oof_logits_runB_lucasboesen_lora24_s7.npy`
- float32 (2699, 18), all finite, range [−18.01, 15.61].
  `classes.json` == CLASSES. `train_row_alignment.txt` documents the sha256
  of the newline-joined train `id` column in file order; `fold_*.npy` gives
  the 5 fold ids. Rows are in train.csv order.

### utkarsh-two-stage — `lora_oof_logits.npy`
- float32→float64 (2699, 18), all finite. No classes key in the file; column
  order taken as CLASSES — confirmed by the exact reproduction of the repo's
  reported 0.5594 (exp94). `folds.npy` (2699,) int64, folds 0–4 of 539–540 rows.
  `stage2_{0..3}_valid_logits.npy` (540/540/540/539 rows) + `valid_idx.npy`.

## 4. OOFs produced — `code/lora_*_oof.npy` (all (2699, 18), float32, CLASSES order)

Center readout = per-prompt-centered features @ `center_coef`.T +
`center_intercept` (exp62 recipe; centering uses only the validation rows'
own prompt groups, no labels). Plain readout = raw features @
`plain_coef`.T + `plain_intercept`.

| file | source | argmax BA (full 2699) | grouped-5-fold argmax BA mean [folds] |
|---|---|---|---|
| `lora_fivefold_center_oof.npy` | fivefold outer0–4, center | **0.5964** | 0.5965 [0.5556, 0.5778, 0.6259, 0.6148, 0.6082] |
| `lora_fivefold_plain_oof.npy` | fivefold outer0–4, plain | 0.4816 | 0.4815 [0.4667, 0.4722, 0.4926, 0.5056, 0.4706] |
| `lora_s7_center_oof.npy` | s7 job_0–4, center | **0.5960** | 0.5960 [0.5704, 0.5778, 0.6407, 0.6000, 0.5913] |
| `lora_s7_plain_oof.npy` | s7 job_0–4, plain | 0.4804 | 0.4804 [0.4722, 0.4630, 0.4963, 0.4981, 0.4725] |
| `lora_dariush_oof.npy` | dariush precomputed plain | 0.4804 | 0.4804 [0.4722, 0.4630, 0.4963, 0.4981, 0.4725] |
| `lora_utkarsh_oof.npy` | utkarsh two-stage precomputed | **0.5594** | 0.5594 [0.5444, 0.5463, 0.5759, 0.5741, 0.5561] |
| `lora_tokattn_oof.npy` | tokattn precomputed probs | 0.3938 | 0.3938 [0.4111, 0.3574, 0.3870, 0.3722, 0.4413] |
| `lora_tokattn_debl23_oof.npy` | tokattn-debl23 precomputed probs | 0.4108 | 0.4108 [0.3944, 0.4093, 0.4056, 0.4185, 0.4262] |
| `lora_tokattn_q8l22_oof.npy` | tokattn-q8l22 precomputed probs | 0.3701 | 0.3701 [0.3778, 0.3444, 0.3815, 0.3259, 0.4208] |
| `lora_fivefold_npz_center_s{0,1,2}_oof.npy` | bundle `lora24_oof.npz` center slices | 0.4697 / 0.4908 / 0.5535 | see §5 |
| `lora_fivefold_npz_plain_s{0,1,2}_oof.npy` | bundle `lora24_oof.npz` plain slices | 0.4816 ×3 (identical) | 0.4815 |

Per-fold (single-fold) argmax BAs, for the record:
- claude-head fold0 (n=539): plain **0.4838** (reproduces published 0.4838 exactly), center **0.6378** (reproduces published 0.6378 exactly).
- instyle fold0 (n=539): plain 0.5156, center 0.5972.
- fivefold outers, center: 0.6045 / 0.5926 / 0.5963 / 0.5963 / 0.5926; plain: 0.4559 / 0.4889 / 0.5019 / 0.4963 / 0.4648.
- s7 jobs, center: 0.5926 / 0.5988 / 0.5907 / 0.5944 / 0.6037; plain: 0.4759 / 0.4613 / 0.4667 / 0.5000 / 0.4981.
- qwen25 jobs (partial), center: 0.5852 / 0.5434 / 0.5741; plain: 0.4852 / 0.4691 / 0.4944.

## 5. Discrepancy worth knowing

The bundle's precomputed `lora24_oof.npz` center slices score **lower**
(0.4697 / 0.4908 / 0.5535) than the center OOF rebuilt here from the same
dataset's per-fold features + readouts (0.5964 fivefold, 0.5960 s7). The
`plain` slices agree exactly (0.4816), so the features/readouts match — the
difference is in how the bundle's `center` variants were built (different
centering and/or mixture weights; slice 2 is strongest, and the
`mixture_0.2[2]` variant reaches 0.5886). The rebuilt OOFs use the exp62
recipe (per-prompt centering of the validation rows, then `center_coef`),
which also reproduces the published claude-head numbers exactly, so the
rebuilt files are the ones to trust. The bundle slices are still saved
(`lora_fivefold_npz_*_oof.npy`) for comparison.

## 6. What is still missing for a full rebuild

- **claude-head / instyle full coverage**: only fold0 (539 rows, 30 prompts)
  is public. The `final/` adapter+readout is trained on all 2699 rows, so it
  cannot be used as OOF. To get a 2699-row claude-head center OOF (the
  strongest single readout, 0.6378 on its fold) one would need the other 4
  fold adapters — they were never published — or retrain them on GPU.
  ⚠️ Do NOT apply the claude-head `center_coef` to the lora24 fivefold/s7
  features on the 2160 non-outer0 rows: exp83 showed that scores 0.9366 and
  is contamination (the readout was trained on those rows' labels).
- **qwen25-instyle full coverage**: only 3 of 5 jobs published (1619/2699).
  Jobs 3–4 are missing from `ntl-public-heads`; no other dataset was found
  carrying them.
- **Two-stage full features**: `nishantdahal/ntl-two-stage-lora` and
  `prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters` publish adapters only, no
  validation features. Only utkarsh's precomputed (2699, 18) logits are
  available (0.5594 argmax — the strongest precomputed OOF here).
- **Test-set features**: none of these datasets contain test features; all
  OOFs are train-only. A submission still needs the notebook to recompute
  features on the hidden test (GPU) or a different transfer.
- **GLM/Qwen/Kimi backbones**: no public LoRA-head dataset found for the
  halley GLM-4-9B features or a Qwen/Kimi-specific head; `halley1812` has no
  Kaggle datasets under that name.

## 7. Files produced

- `code/lora_heads_report.md` (this file)
- `code/lora_heads_inventory.json` — machine-readable summary of all scores
- `code/lora_fivefold_{center,plain}_oof.npy`, `code/lora_s7_{center,plain}_oof.npy`
- `code/lora_{dariush,utkarsh,tokattn,tokattn_debl23,tokattn_q8l22}_oof.npy`
- `code/lora_fivefold_npz_{center,plain}_s{0,1,2}_oof.npy`
- `resources/lora-heads/` — 52 downloaded data files, 756 MB
- Scripts (scratch, not in repo): `/tmp/dl2.py`, `/tmp/inventory_lora.py`,
  `/tmp/kaggle_full.py` (untruncated Kaggle API reads + `?file_name=` download)

## 8. Method notes (for reproducibility)

- Object-dtype `ids`/`classes` arrays inside the npz files are pickled
  strings. They were decoded with a restricted unpickler allowing only
  `numpy._core.multiarray._reconstruct`, `numpy.ndarray`, `numpy.dtype`
  (payload contents verified first with `pickletools.dis`: only those
  globals + a plain list of id strings). All numeric arrays loaded with
  `allow_pickle=False`. No `.py` from any dataset was run.
- Coverage was checked by exact match against `resources/name-that-llm/train.csv`
  `id` column; 0 unknown ids in every file.
- The grouped-5-fold BA is a resampling of the fixed OOF matrix, not a refit.
