# 159 — Orthogonal OOF mining: non-Qwen3-14B backbones (research only, 2026-11-20)

**Mandate:** find published OOF probability/logit matrices or fold-held-out readouts from a
backbone family **other than Qwen3-14B**, to break the F2 redundancy wall against the active
gate (TS14B centered, `w_ts=0.45`, gate `0.7436545527933395`, target `0.765`, gap `0.0213`).

**Constraints respected:** web research only via `exa`/`web`/Kaggle CLI/HF API; no GPU job;
no file >20 MB downloaded; no submission, no kernel push; **no file written except this report**.
All OOF arrays analysed below (194,456 bytes each) were streamed into memory and never saved.

---

## 0. Executive summary — top 3 by expected F1+F2+F3 pass probability

| Rank | Candidate | Family | Why ranked here | Blocking issue |
|---:|---|---|---|---|
| **1** | `halley1812/name-that-llm-artifacts` → `artifacts/oof/llama8b_p2x.npy` **+ centered OOF rebuilt from `fold{k}/val_feats.npy` × `centered` head** | **Llama-3.1-8B** | Documented prompt-disjoint GroupKFold **with per-fold `val_idx.npy` (verified: 540/540/540/540/539, union=2699, zero cross-fold prompt overlap)**; `centered.weight` present in every `fold{k}/heads.pt`; different feature space (8x4096=32,768-d, layers 2/4/6/8/12/16/20/24) from TS14B (8x5120=40,960-d). Plain OOF: BA **0.5946**, outer0 **0.6289 PASS F1**. | Plain OOF corr **0.958 FAIL F2**; centered variant (the mechanism that made TS14B orthogonal) is **not published** — must be computed from `val_feats.npy` (34.8 MB/fold, 5 files ~174 MB) + `heads.pt` (4.9 MB/fold), **pure matmul, no GPU needed**. |
| **2** | Same repo → `artifacts/oof/q27b_p2x.npy` **+ centered variant** | **Qwen3.8-27B NF4** (48-layer, 4-bit; largest non-14B backbone found) | **Best measured additive gain of the whole repo: +0.0045** at w=0.05 (proxy gate). BA **0.6042** (>=0.60), outer0 **0.6030 PASS F1**, centered head present (9x5120=46,080-d, layers 4/8/12/16/24/32/40/44/48 — genuinely different from TS14B). Fold manifest verified. | Plain corr **0.938 FAIL F2**; centered OOF not published (needs `val_feats.npy` ~108 MB/fold). Still Qwen lineage → F2 risk remains highest. |
| **3** | Same repo → `artifacts/oof/deberta_p2x.npy` | **DeBERTa-v3-large** (encoder, not a decoder LLM at all) | **Closest F2 near-miss: corr 0.893 vs threshold 0.88**; BA **0.5576**, outer0 **0.5714 PASS F1**. Genuinely different architecture/feature space → best chance that re-computing F2 against the *active* TS14B-gated base drops below 0.88. Fold `val_idx.npy` verified. | Gain **-0.0015 FAIL F3** on proxy gate; no `centered` head (encoder head, `heads.pt` absent). Would need a novel combination (e.g. residualisation or a different readout) to clear F3. |

**Honest bottom line:** no *published, ready-to-use* signal from a different family passes all three
guards. Every strong backbone (BA >=0.55) has corr 0.89-0.96 against the proxy gate → **F2 fails**;
every F2-passing signal (corr 0.77-0.83) is too weak (BA 0.41-0.49) → **F3 fails**. The most
promising *actionable* route is not a new download but a **new readout**: compute the published
**centered** heads on the already-published per-fold `val_feats.npy` of the Llama / OLMo / Gemma /
GLM / 27B models. That is exactly the transformation that turned TS14B's plain 0.48 into the
dominant centered signal, and it requires only CPU matmul.

---

## 1. Primary discovery — `halley1812/name-that-llm-artifacts` (Hugging Face)

* **URL:** https://huggingface.co/datasets/halley1812/name-that-llm-artifacts
* **Author:** halley1812 · ~91 GB mirror-style research dump · no dataset card (API `cardData=null`, no root README) — **this is why prior writeups missed it**.
* **API listing:** `https://huggingface.co/api/datasets/halley1812/name-that-llm-artifacts/tree/main/artifacts/oof`
* **Key OOF folder:** `artifacts/oof/` — **71 files**, each a `(2699, 18)` float32 **softmax probability** matrix (194,456 bytes). `artifacts/models/<name>/oof_logp.npy` holds `log()` of the same array (verified: `max|exp(logp)-p| = 0.0`).
* **Exact file names (non-Qwen3-14B families):**
  * `artifacts/oof/llama8b_p2x.npy`, `llama8b_p2x_s1.npy`, `lora8b_e2.npy`, `lora8b_p2.npy`, `lora8b_p4.npy`, `lora8b_p5.npy`, `lora8b_v1.npy` (+ `_s1` seeds)
  * `artifacts/oof/gemma9b_v1.npy`, `gemma9b_v1_s1.npy`
  * `artifacts/oof/glm9b_p4.npy`, `glm9b_p4_s1.npy`
  * `artifacts/oof/olmo13b_p4.npy`, `olmo13b_p5.npy` (+ `_s1`)
  * `artifacts/oof/q27b_p2x.npy`, `q27b_p2x_s1.npy`, `q38_27b_fz4.npy`
  * `artifacts/oof/deberta_p2x.npy`, `deberta_p2x_seed1.npy`, `electra_fz.npy`, `desklib_fz.npy`, `qwen25_7b_fz.npy`
  * (Qwen3-14B, already covered by TS14B: `lora14b_e2`, `lora14b_p2x`, `lora14b_p4`, `lora14b_p9`, `lora14b_p10`, `lora14b_v1`, `pub_q14v5` ...)
* **Label order (CRITICAL):** NOT alphabetical. Column order is the repo's `ntl/data.py -> LABELS`:
  `gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, gemini-3.1-pro-preview,
  gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash, claude-fable-5, claude-opus-4-6,
  claude-opus-4-8, claude-opus-5, claude-sonnet-5, qwen3.8-max, glm-5.3, glm-5.3-flash, kimi-k3`.
  Using alphabetical order gives BA 0.158 (near chance); with the correct permutation all backbones agree exactly. Rows are in `train.csv` order.
* **Author-reported strength:** `kaggle/build/ntl-code/candidate.json` -> `_oof: 0.652` for the
  OLMo13B-p4 + lora14b-p2x + lora14b-p4 + q14v5 blend, with per-member deltas
  `[0.0142, 0.0033, 0.0256]`. No per-component BA published.

### 1.1 Fold-exclusion evidence — the strongest found in this whole session

* Source code shipped: `kaggle/build/ntl-code/src/ntl/data.py`:
  > "Test prompts never appear in train, so every split here is grouped by `prompt_id`"
  ```
  def make_folds(df, n_splits=5, seed=42):
      prompts = df["prompt_id"].unique()
      perm = {p: i for i, p in enumerate(rng.permutation(prompts))}
      folds[va] = k  for k, (_, va) in enumerate(GroupKFold(n_splits).split(df, groups=groups))
  ```
  `ntl/blend.py` documents nested OOF weight fitting (inner folds, weights chosen on other folds).
* Per-fold manifests: `artifacts/models/<name>/fold{k}/val_idx.npy`, `val_logp.npy`,
  `val_feats.npy`, `distract_feats.npy`, `heads.pt`, `meta.json`, `adapter/`.
  **Verified directly** for gemma9b_v1, llama8b_p2x, olmo13b_p4, glm9b_p4, q27b_p2x, deberta_p2x:
  fold sizes **540 / 540 / 540 / 540 / 539**, union = **all 2699 unique row indices**,
  **zero pairwise prompt overlap**. `oof_logp.npy[val_idx] == val_logp.npy` exactly → the OOF array
  really is assembled from the held-out fold model.
* Our outer0 (539 rows) is a **different split**: overlaps with halley folds are
  108 / 54 / 72 / 198 / 107 — so our F1 test is not trivially one of their held-out folds.
* Empirical leak check: outer0 accuracies 0.57-0.64 for the strong models (vs 0.48 clean
  reference and 0.82-0.93 for known contaminated readouts). **No arithmetic contamination detected.**
* Caveat: no `train_sha256` published; alignment was established by row count, the exact fold-index
  partition, and the identical class permutation across all 71 arrays.

### 1.2 Centered readout availability

`heads.pt` in each `fold{k}/` contains `norms.{j}.{weight,bias}`, `plain.{weight,bias}` **and**
`centered.{weight,bias}` for all LoRA backbones checked: gemma9b_v1 (9x3584), llama8b_p2x
(8x4096), olmo13b_p4/p5 (9x5120), glm9b_p4 (9x4096/5120), q27b_p2x (9x5120), lora8b_p5,
lora14b_e2. Encoders (`deberta_p2x`, `q38_27b_fz4`, `qwen25_7b_fz`, `desklib_fz`, `electra_fz`)
have no fold `heads.pt`.
**The published `artifacts/oof/*.npy` are the plain-head fold validation log-probs** (verified
`oof_logp[val_idx] == val_logp`). The centered head is present but **not exported as OOF** — it can
be reconstructed on CPU as `centered_evidence(val_feats, groups, centered_w, centered_b, loo=True)`
from `kaggle/build/ntl-code/src/ntl/transductive.py`.

### 1.3 Measured metrics on our protocol (research-only computation)

Proxy gate = the 11 OOF signals of exp134 ALL_FULL with mean weights
(`U .021, T .057, C24 .203, MIS .142, OLM .023, MB .105, L3 .117, Q14 .038, Q8 .174, TSVM .027, LGB .092`),
k=2 cross-fitted sampling as in exp157. **This proxy omits TS14B (w=0.45), so F2/F3 numbers are
indicative and must be recomputed against the active gate before any decision.**
`gain` = best delta k=2 BA over fixed weights w in {0.05,0.10,0.15,0.20} (not full cross-fitted refit).

| OOF file | Backbone | Standalone BA | outer0 acc (F1<0.75) | corr to proxy gate (F2<0.88) | best gain (F3>+0.005) | centered head |
|---|---|---:|---:|---:|---:|:---:|
| `q27b_p2x.npy` | Qwen3.8-27B NF4 LoRA, 9 pooled layers incl. 32/40/44/48 | **0.6042** | 0.6030 OK | 0.938 FAIL | **+0.0045** weak | YES |
| `lora14b_e2.npy` | Qwen3-14B (same family — reference only) | 0.6205 | 0.6382 OK | 0.931 FAIL | -0.0039 FAIL | YES |
| `llama8b_p2x.npy` | **Llama-3.1-8B** | **0.5946** | 0.6289 OK | 0.958 FAIL | +0.0009 FAIL | YES |
| `olmo13b_p5.npy` | **OLMo-2-1124-13B** | **0.5901** | 0.5807 OK | 0.947 FAIL | +0.0009 FAIL | YES |
| `olmo13b_p4.npy` | **OLMo-2-1124-13B** | 0.5864 | 0.5733 OK | 0.946 FAIL | +0.0000 FAIL | YES |
| `glm9b_p4.npy` | **GLM-4-9B-0414** | 0.5872 | 0.5918 OK | 0.956 FAIL | -0.0043 FAIL | YES |
| `lora8b_p5.npy` | Qwen3-8B | 0.5931 | 0.6030 OK | 0.962 FAIL | -0.0048 FAIL | YES |
| `gemma9b_v1.npy` | **Gemma-2-9B** | 0.5779 | 0.5770 OK | 0.952 FAIL | -0.0032 FAIL | YES |
| `deberta_p2x.npy` | **DeBERTa-v3-large** (encoder) | 0.5576 | 0.5714 OK | **0.893** near-miss | -0.0015 FAIL | NO |
| `electra_fz.npy` | ELECTRA-large (encoder) | 0.4123 | 0.4230 OK | 0.784 OK | -0.0017 FAIL | NO |
| `desklib_fz.npy` | ModernBERT-style encoder (frozen) | 0.4138 | 0.4304 OK | 0.800 OK | +0.0009 FAIL | NO |
| `qwen25_7b_fz.npy` | Qwen2.5-7B frozen | 0.4271 | 0.4527 OK | 0.784 OK | -0.0059 FAIL | NO |
| `q38_27b_fz4.npy` | Qwen3.8-27B frozen (4 layers) | 0.4330 | 0.4490 OK | 0.788 OK | +0.0009 FAIL | NO |
| `pub_q14v5.npy` | Qwen3-14B (public fold adapters) | 0.6339 | 0.6494 OK | 0.937 FAIL | -0.0003 FAIL | YES (same family) |
| `tfidf_svc_C0.5_pool0.15_poolv2_ex-oleg.npy` | 4-view LinearSVC | 0.4875 | 0.5102 OK | 0.820 OK | -0.0056 FAIL | n/a |
| `smoke_s1.npy`, `glm_smoke_s1.npy`, `olmo_smoke_s1.npy`, `famspec_svc_*.npy` | smoke tests / degenerate | ~0.056-0.062 | chance | — | <=0 | — |

**Interpretation:** F2 is the real wall. Strong backbones all converge on the same lab-level
decision geometry as the gate (corr >=0.89). This repo's centered heads — not in the published OOF —
are the only realistic way to change that geometry, because centering removes prompt nuisance and
produces a different discriminant direction (exactly the TS14B story: plain 0.48 -> centered 0.69+).

---

## 2. Other candidates from different families

### 2.1 `alexchilton` sibling two-stage adapters — Gemma-2-9B / Llama-3.1-8B / Mistral-7B / OLMo-2-7B
* **URLs:**
  * https://www.kaggle.com/datasets/alexchilton/ntl-ts-gemma2-9b
  * https://www.kaggle.com/datasets/alexchilton/ntl-ts-llama31-8b
  * https://www.kaggle.com/datasets/alexchilton/ntl-ts-mistral7b
  * https://www.kaggle.com/datasets/alexchilton/ntl-ts-olmo2-7b
  * https://www.kaggle.com/datasets/alexchilton/ntl-ts-q3-8b
  * Companion writeup: https://www.kaggle.com/code/alexchilton/name-that-llm-0-651-all-public-what-failed , `Name That LLM 0.704 | What Moved the Board`.
* **Files per dataset:** `meta.json`, `heads.safetensors` (`norms.*`, `plain.*`, `centered.*`), `adapter/{adapter_config.json,adapter_model.safetensors}`, `anchor_features.npz`. **No OOF probability matrix published.**
* **Reported per-fold held-out BA (plain+centered heads):** Gemma-2-9B 0.620/0.591/0.626/0.652/0.642 **mean 0.626**; Llama-3.1-8B 0.635/0.609/0.644/0.669/0.668 **mean 0.645**; OLMo-2-7B 0.632/0.598/0.646/0.648/0.643 **mean 0.633**; Mistral-7B "not recorded".
* **Fold evidence:** 5-fold `GroupKFold` on `prompt_id`, two-stage recipe; triples from same prompt, seed 42, 24 kept layers, 8 pooled depths. Good.
* **Centered readout:** YES (`centered.*` in `heads.safetensors`), plus `anchor_features.npz` for prompt centering at inference.
* **Feature space:** 8xhidden (Gemma 3584, Llama 4096, Mistral 4096, OLMo 4096) vs TS14B 8x5120 → different.
* **Verdict:** strong, clean, orthogonal *by construction*, but **requires GPU feature extraction** (not possible in research-only mode). Best long-term candidate if the halley centered route fails.

### 2.2 `takasuh168/name-that-llm-q27-twin-fold-heads` — Qwen3.8-27B, fold-specific centered heads
* URL: https://www.kaggle.com/datasets/takasuh168/name-that-llm-q27-twin-fold-heads (56.5 MB, v2)
* Files: `centered_head_fold{0..4}.pt` (330 KB each), `q27_twin_fold{0..4}.npz` (~707 KB each), `q27_twin_head.npz`, `svc_coef.npy` (38.9 MB), `char/word/shape/small_{vocab,idf}`, `meta.json`, `v13_best_params.json`.
* Base dataset: https://www.kaggle.com/datasets/takasuh168/name-that-llm-q27-twin-head — card: "Trained head using official competition data and **Qwen3.8-27B OOF features**."
* **Fold evidence:** explicit five fold-specific centered heads + fold-specific twin npz; promising but **unverified** — no published fold manifest/BA, and "OOF features" provenance is the author's claim only. Must check `meta.json` + npz keys and run the outer0 guard.
* **Centered readout:** YES by name (`centered_head_fold*`).
* **Feature space:** Qwen3.8-27B twin (likely 5120-d or 20480-d SVC-augmented) — different from Qwen3-14B.
* **Verdict:** high curiosity, low cost (small files), needs inspection; rank below 2.1 because provenance is weaker.

### 2.3 `abh001/ntl-frozen-lm-features-train` — EmbeddingGemma-2 (different family), frozen features
* URL: https://www.kaggle.com/datasets/abh001/ntl-frozen-lm-features-train
* Files: `embeddinggemma2_document.npy` `[2699,768]` float16 **4.1 MB**, `index.csv` (`id,prompt_id,model`, 86 KB), `qwen3_{1p7b,4b,8b}_base_layers.npy` (320/511/818 MB — above limit), `qwen3_*_loglik.npy` (65 KB each), `manifest*.json`.
* **Leakage:** features from **frozen** models, no training on official labels → leak-safe at feature level; author explicitly notes "split by `prompt_id`" for evaluation.
* **No OOF matrix / no reported BA** — you would fit a small LR/LinearSVC head with GroupKFold locally on the 768-d embeddings. Cheap CPU experiment, genuinely different backbone (Google EmbeddingGemma-2), plausible F2 <0.88 because it is an embedding model rather than a generative readout.
* **Verdict:** best "build-your-own" F2 play; cheap, but standalone BA likely low (~0.25-0.35 based on our earlier embedding experiments) → F3 risk high.

### 2.4 Already in the gate — do not re-mine
* `emmanuelocheme/ntl-oof-mistral-olmo-lora` — Mistral-7B-v0.1 / OLMo-2-7B, `oof_mistral7b.csv`, `oof_olmo2_7b.csv`, GroupKFold(5) on prompt_id, BA 0.586/0.576/0.602. **Already signals MIS + OLM in exp134/149.**
* `antopil/ntl-oof-anto-pil` — `oof_llama3_8b_lora.csv`, `oof_qwen3_14b_lora.csv`, `oof_qwen3_8b_lora.csv`, `oof_tfidf_svm.csv`. **Already signals L3/Q14/Q8/TSVM.**
* `dariushafshar/ntl-oof-logits-one-public-lora24-run` — `oof_logits_runB_lucasboesen_lora24_s7.npy` + `fold_*.npy` + `train_row_alignment.txt`, BA 0.4804. **Already C24.**
* `gougou1/ntllm-4b-soft` (`oof_4b.csv`), `gougou1/ntllm-9b-soft` (`oof_9b.csv`), `ruifspinto/ntl-exp020-oof`, `kirito1sasa/ntl-exp005-oof`, `xiewenwei29/name-that-llm-w11-oof-eval` (`w11_oof_eval.npz`) — all tested exps 133/137/138, rejected or absorbed.
* `harshitakumari256/ntl-atlas-bundle` (`oof_all.parquet`), `utkarshkviim/ntl-lora-v3-qwen3-artifacts` (`lora_oof_logits.npy`, `tfidf_oof_scores.npy`) — already in gate.
* `nuridudak/ntl-two-stage-encoders` (ModernBERT + DeBERTa, `light_members.npz` 136 MB) — ModernBERT already tested (exp127, small gain only); `desklib_fz` local attempt gave acc 0.073 (misaligned/full-fit), do not trust it as a new signal.

---

## 3. Explicitly CONTAMINATED or rejected — do not test

| Dataset / artifact | Reason |
|---|---|
| `zhuyu2/name-that-llm-weights` — modernbert-large, deberta-v3-large x2, bge-m3, Qwen3-1.7B | Card: "5 members **finetuned on 100% of the train split**". In-sample on our outer0 -> any high BA is contamination. |
| `lightningv08/.../qwen38-27b-gsq3` (Qwen3.8-27B NF4) | README: adapters trained on 28,390 external + **two official epochs**, "Final weights use all official training rows and are NOT out-of-fold". |
| `dhruvtibarewal/nlm-l24-adapters-v5` `ll8v5_f*` | exp143: outer0 **0.820** vs clean 0.4838 -> adapters saw evaluation prompts despite `_f*` names. |
| `shadowes/ntl-oof-restore` | exp135: outer0 **0.931** -> contaminated. |
| TS14B **plain** readout | exp150/151: outer0 **0.8163** -> contaminated; only `centered` is admissible. |
| Swaroopmeher centered Qwen3-14B | outer0 0.718 PASS but F2 corr **0.900 FAIL**, gain -0.0039. |
| q35 `qwen14_center` (lightningv08/ntl-oof-q35-heads) | F1 0.521 / F2 0.785 PASS, F3 -0.0216 FAIL (too weak, dilutes TS14B). |
| `smoke*`, `glm_smoke_s1`, `olmo_smoke_s1`, `famspec_svc_*` in halley repo | Degenerate BA ~0.056-0.062 (chance). |
| `anilmittal/ntl-deberta-frozen-gemini-features` | 4-class `__OTHER__` logits, local ids, zero overlap with train (already excluded). |
| `nakagawaren0805/nllm-glm-logits-train` (`glm53_train_part000_*`) | GLM token-level likelihood features, not an 18-class OOF readout; exp140 GLM likelihood already null in cross-fit. |

---

## 4. Recommended next actions (for the primary agent, not performed here)

1. **Highest expected value, zero GPU:** for `llama8b_p2x`, `olmo13b_p5`, `gemma9b_v1`, `glm9b_p4`, `q27b_p2x`, download only `artifacts/models/<name>/fold{k}/val_feats.npy` + `heads.pt` (~35-110 MB/fold), rebuild the **centered** OOF by the repo's own `ntl/transductive.py::centered_evidence` with prompt groups, align to `train.csv` by `val_idx.npy`, then run **F1 before F2/F3** in `guarded_accept()`. The centered head is a different discriminant from the published plain OOF — this is the single change that previously produced +0.15-0.23.
2. **Cheap second test:** draw `deberta_p2x.npy` (194 KB) into the active gate and **recompute F2 with TS14B included**. Proxy corr 0.893 is 0.013 above threshold; if the active gate shifts it under 0.88, re-fit its weight cross-fitted — F3 was -0.0015 on the proxy, so this is a long shot but the cheapest one.
3. **If both fail:** inspect `takasuh168/name-that-llm-q27-twin-fold-heads` (`meta.json`, `q27_twin_fold*.npz` keys, 5 x 330 KB heads) — fold-specific centered 27B heads may already encode a leak-free centered OOF with no GPU.
4. **If still short:** `alexchilton` Gemma-2-9B / Llama-3.1-8B adapters need GPU feature extraction; reserve for after the CPU routes are exhausted.
5. **Do NOT** re-test the contaminated list in section 3, and **do NOT** cite any of these BA numbers as proof of target attainment — all are research measurements against a proxy gate that omits TS14B.

---

## 5. Method / reproducibility notes

* Searches: `exa search/fetch`, `web search`, Kaggle CLI `datasets list -s`, `datasets files`, HF
  API `/api/datasets?search=...` and `/api/datasets/{id}/tree/main/...?recursive=true`.
* All quantified BA/corr/gain values were computed **in memory** by streaming the 194 KB `.npy`
  files from `https://huggingface.co/datasets/.../resolve/main/...` with `urllib` + `numpy`,
  using the local `assets/inputs/name-that-llm/train.csv`, local `outer0` ids from
  `assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz`,
  and the same normalisation/k=2 sampler as `tmp/157_q35_guard.py`.
* The correct column permutation was recovered by Hungarian matching of true labels to predicted
  columns and cross-validated across all 71 arrays; it matches the repo's published `LABELS` list.
* No GPU jobs, no kernel pushes, no submissions, no files other than this report were written.
