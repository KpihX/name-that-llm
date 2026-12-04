# GLM-4-9B Backbone Audit — Name That LLM

**Date:** 2026-11-21 · **Agent:** autonomous GLM-family researcher (subagent)
**Scope:** search Kaggle + HuggingFace + web for a GLM-4-9B / GLM-4-9B-Air adapter with
documented fold-held-out provenance; download small manifests first; run the blocking
outer0 prefilter (F1/F2/F3) on real candidates; assess Kaggle notebook attachability.
No `nbs/` edits, no submissions, no secrets. All model compute ran on xssh GPU hosts.

---

## 1. Search inventory

Sources: `kaggle datasets list -s` (glm 9b ntl / glm 4 9b name that llm / glm9b / ntl glm),
HF datasets+models API (`name-that-llm`, `ntl`, `ntl lora`), `exa search`, direct
Kaggle dataset-page fetch. **No GLM-4-9B-Air NTL adapter exists** in any searched source.

| Candidate source | What it is | Fold-held provenance |
| :--- | :--- | :--- |
| `mathleteutd/ntl-two-stage-lora24-members-q8-glm9` | two-stage LoRA24 members, GLM-4-9B (`glm9v3`, `glm9v3_f0..f4`) + Qwen3-8B (`q8v7*`) | **Card**: 5 prompt-grouped fold fits ("each never saw its held-out prompts"), OOF BA 0.597. `meta.json` has **only** `labels`+`cfg` — no `fold`/`sealed_prompts`/`oof` keys, no val_idx/oof files |
| `halley1812/name-that-llm-artifacts` → `glm9b_p4` | GLM-4-9B fold0..fold4 + stage1, per-fold `val_feats.npy`/`val_idx.npy`/`heads.pt` | **Yes** (val_idx 540/540/540/540/539, zero prompt overlap). Already mined in STATE §§2d/14 |
| `nakagawaren0805/nllm-glm-logits-train` | GLM-5.3/-flash token-likelihood packs | No — full-train likelihood, no folds |
| `nischaydnk/ntl-glm-stage` | GLM layer-segment scoring pipeline | No — inference code |
| `hansamaqht/name-that-llm-glm-extra` | extra passages/prompts CSV | No — data only |
| `yauwes/…sota-artifacts`, `RoschildRui/namethatllm_e36` (HF) | OOF caches / full Qwen checkpoints | No GLM fold adapter |
| `swaroopmeher/glm-4-9b-trunc25-ntl` (Kaggle model) | base weights only (lucasboesen notebook output) | n/a — base, not adapter |

---

## 2. Main candidate: `mathleteutd/…::glm9v3`

**Manifest (48 files, 1.33 GB):** `glm9v3` + `glm9v3_f0..f4` (GLM-4-9B, 95.22 MB adapter
+ 4.99 MB `heads.pt` + 601 B `meta.json` each) and `q8v7*`. Only GLM family in scope.

**meta.json:** `labels` = canonical 18-class list (identity permutation);
`cfg` = `{keep:20, layers:[2,4,6,8,10,12,16,20], max_len:384, eos_id:null,
no_final_norm:true, base:"glm4_9b_trunc25", r:16, alpha:32}`.
`heads.pt` = 8 × LayerNorm(4096) + `plain` (18×32768) + `centered` (18×32768) heads.

**Base:** GLM-4-9B first 25 layers (`lucasboesen/name-that-llm-glm4-9b-trunc25`,
11.44 GB, `model_type=glm4`, `hidden_size=4096`). Readout geometry identical to project
guard logic (tmp/153/113): masked mean-pool at 8 depths, per-depth LayerNorm, concat →
32768-d, per-row centering for the `centered` head.

**Provenance caveat:** fold-held status is documented in the dataset *card* only; the
machine-readable `meta.json` lacks `fold`/`sealed_prompts`/`oof`, and no val_idx ships.
Fold split cannot be aligned to canonical `outer0` from published metadata alone — the
same provenance gap that burned the project (shadowes 0.931, ll8v5 0.820). We therefore
relied on the empirical outer0 prefilter plus a per-fold OOF reconstruction using the
project's `folds.npy` (f_k scores fold k), with explicit fold-index assumption recorded.

---

## 3. Blocking guard results

| Candidate / readout | F1 outer0 (<0.75) | F2 corr (<0.88) | F3 gain (>+0.005) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **glm9v3 centered** | **0.586271 PASS** | **0.704153 PASS** | **+0.001687 FAIL** | **REJECT — non-additive** |
| glm9v3 plain | 0.730983 PASS | 0.881907 FAIL (marginal) | not computed | REJECT (plain readout leaks geometry, as usual) |
| halley1812 glm9b_p4 centered (reference) | 0.6883 PASS | 0.8680 PASS | +0.00124 FAIL | REJECT — redundant (STATE §§2d/14) |

Prefilter detail (539 outer0 rows, `tmp/240_glm9b_outer0_prefilter.py`):
`glm9v3_f0` centered 0.5788 / plain 0.7458; `glm9v3_f1` centered 0.5733 / plain 0.6976
(both PASS F1). Authoritative OOF-based F1 = 0.586271.

**F3 cross-fitted gate** (`tmp/242_glm9b_f3_gate.py`, baseline 0.743654553 reproduced
exactly): gate + glm9v3 = 0.745341474 → **gain +0.001687 < +0.005 → FAIL**. The signal
is clean (F1) and genuinely orthogonal (F2 0.704, the most orthogonal GLM signal seen),
but adds only ~0.0017 under the canonical k=2 cross-fitted protocol — far below the
mandatory +0.005. Same failure mode as the entire centered family (STATE §2d: five
centered backbones gains +0.0011…+0.0044, inter-correlation 0.912–0.943).

Metas: `assets/outputs/glm9b_outer0_prefilter_partial.json`, `glm9b_f1f2_meta.json`,
`glm9b_f3_gate_meta.json`.
**OOF extracted atomically** to `assets/outputs/glm9b_glm9v3_centered_oof.npy` (and
`…_plain_oof.npy`, 2699×18, all finite, per-fold atomic `os.replace` writes).

---

## 4. Notebook attachability

Kaggle direct-upload ceiling = **20 GB per dataset/file** (2026).
- Adapter dataset: 1.33 GB → attachable as `dataset_source`.
- Base model: 11.44 GB single safetensors → attachable (under 20 GB).
Combined ≈ 12.8 GB — within limits if kept as two sources. **Not the blocker**; the
blocker is F3 non-additivity.

---

## 5. Verdict table

| Candidate | Fold metadata | F1 outer0 | F2 | F3 | Size | Notebook-attachable? | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| mathleteutd `glm9v3` (centered) | Card: 5 prompt-grouped folds; meta.json: none | 0.5863 PASS | 0.7042 PASS | +0.0017 FAIL | 1.33 GB + 11.44 GB base | Yes | **REJECT — non-additive** |
| halley1812 `glm9b_p4` | Yes (val_idx, zero overlap) | 0.6883 PASS | 0.8680 PASS | +0.0012 FAIL | ~200 MB (local) | Yes | REJECT — redundant |
| nakagawaren nllm-glm | No (full-train likelihood) | — | — | — | 9 MB | Yes | REJECT — not fold adapter |
| nischaydnk ntl-glm-stage | No (pipeline code) | — | — | — | 18 KB | Yes | REJECT — not fold adapter |
| hansamaqht glm-extra | No (data only) | — | — | — | 135 KB | Yes | REJECT — not fold adapter |

---

## 6. Conclusion

No GLM-4-9B / -Air backbone with verifiable fold-held provenance is *additive* to the
current gate. `mathleteutd…::glm9v3` is the only new GLM fold adapter; it passes F1 and
F2 cleanly (F2 0.704 = most orthogonal GLM signal measured) but fails F3 by a wide margin
(+0.0017 vs +0.005 required). With the halley GLM-4-9B already rejected as redundant,
**the GLM family is exhausted** — consistent with STATE §§2d/14/31. No OOF artifact from
this audit should be promoted into the stack; no submission is justified.

### Compute / compliance note
Per hard rule, no model process ran on the local workstation. Prefilter F1 numbers were
obtained before the rule was received; all subsequent model compute (full 2699-row OOF
extraction) ran on **rouloul.polytechnique.fr** CUDA 3090 (22 GB free), not lotte — lotte's
GPU was occupied by another user (12.8 GB) and it had no ML venv. Scripts deployed via
scp, launched with `nohup` + file sentinel, deadline guard 2026-11-23 07:45 UTC, clean
exit with `torch.cuda.empty_cache()`; rouloul GPU verified back to idle (1.9 GB, pre-existing).
