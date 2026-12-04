# Fold-held 27B / GLM backbone audit (exp240, 2026-11-21)

## Scope and decision

Re-verification of exp155 / exp159 / exp186 against the current public state, driven by exp239
(outer1 is intrinsically hard across all 18 current signals, mean 0.5832; only a fundamentally
new signal can move the LB). Searched Kaggle datasets (`datasets list -s` for `ntl 27b`,
`name that llm 27b`, `glm 27b`, `ntl oof 27b`, `ntl 27b fold`, `ntl sealed prompts`, newest
`ntl` by `updated`), HuggingFace datasets API (`halley1812/name-that-llm-artifacts`,
`yauwes/name-that-llm-sota-artifacts`), and Exa/web. Only small manifests and OOF arrays
(194 KB each) were downloaded; no 90 GB model blob, no GPU training, no submission.

**Verdict: NO new fold-held-out 27B-class or GLM-class backbone adapter exists in the public
ecosystem as of 2026-11-21.** Every 27B artifact is either (a) a published fold-held OOF from
the halley repo already mined in exps 159/186/217, or (b) a full-fit adapter with no fold
provenance, or (c) a fold-specific head with no fold manifest and no extraction code. The only
27B/GLM family that passes the F1/F2 pre-filter (`q38_27b_fz4`) is too weak and already
rejected for zero F3 gain. Therefore the exp239 blocker stands: no new signal to add.

Guard thresholds (project canonical): **F1** outer0 accuracy below 0.75 (clean reference
0.4838) applied BEFORE any gain; **F2** correlation to the active 9-signal gate below 0.88;
**F3** cross-fitted k=2 gain above +0.005. F2/F3 were recomputed here with the exp148 gate
(U, C24, MIS, MB, L3, Q14, Q8, TSVM, LGB; exp134 weights), 5 outer folds, Nelder-Mead on
4 folds, 16 k=2 draws on the 5th, correct halley label permutation.

## Candidate table

| Candidate | Fold metadata | F1 outer0 | F2 corr | Verdict | Download size | Notebook-reproducible? |
|---|---|---:|---:|---|---|---|
| `halley1812/.../artifacts/oof/q27b_p2x.npy` (Qwen3.8-27B NF4 LoRA, 9 pooled layers) | YES: GroupKFold(5) on `prompt_id`, `val_idx.npy` 540x5 union 2699 zero overlap, `meta.json` mode=fold; OOF equals val_logp at val_idx | 0.6030 | 0.9385 | **REJECT F2** (redundant); centered variant exp217 passed F1/F2 but no canonical gain | 194 KB OOF; 239 MB adapter + 50-200 MB feats/fold | Yes (dataset attach; halley repo public) |
| `halley1812/.../q27b_p2x_s1.npy` (seed 1) | Same GroupKFold manifest | 0.5547 | 0.9255 | **REJECT F2** | 194 KB | Yes |
| `halley1812/.../q38_27b_fz4.npy` (Qwen3.8-27B frozen, 4 layers) | YES: same GroupKFold; features from frozen backbone, no label leak | **0.4490 PASS** | **0.7867 PASS** | **F1/F2 PASS, F3 FAIL** (gain -0.0015); exp159 already rejected. OOF logits extracted anyway | 194 KB | Yes |
| `halley1812/.../glm9b_p4.npy` (GLM-4-9B) | YES: same GroupKFold, per-fold adapter + centered head | 0.5918 | 0.9568 | **REJECT F2** | 194 KB | Yes |
| `halley1812/.../glm9b_p4_s1.npy` (seed 1) | Same | 0.5677 | 0.9466 | **REJECT F2** | 194 KB | Yes |
| `takasuh168/name-that-llm-q27-twin-fold-heads` (Qwen3.8-27B fold-specific centered heads) | PARTIAL: `centered_head_fold0..4.pt` + `q27_twin_fold0..4.npz`; `meta.json` has labels/weights only, NO fold plan, NO ids, NO OOF, NO extraction code; card claims `strict_lofo_ba=0.6309` | N/A (cannot compute) | N/A | **UNVERIFIABLE — do not integrate.** Head shapes (18,4096) and coef (18,5120) exist but features for outer0 cannot be built from published files | 46.5 MB total (5 x 330 KB heads, 5 x 707 KB npz, 38.9 MB SVC coef) | No (no feature pipeline published; needs 27B base) |
| `takasuh168/name-that-llm-q27-twin-head` | NONE: single head, author card only "trained on official data and Qwen3.8-27B OOF features" | N/A | N/A | REJECT (no fold exclusion, no OOF) | 39 MB | No |
| `nischaydnk/ntl-27b-adapters-pub`, `ntl-27b-e172-e182`, `ntl-27b-e664` (Qwen3.8-27B LoRA r16 SEQ_CLS, e142/e152/e162/e172/e182/e664) | NONE: empty dataset card, only `adapter_config.json` + `adapter_model.safetensors`; no fold plan, no heads, no OOF | N/A | N/A | REJECT (full-fit, no readout, unverifiable) | 215-645 MB total | No |
| `nischaydnk/ntl-glm-stage` | NONE: `ll_head_full.json` is a full-fit head; pipeline scores GLM token likelihood, no group CV | N/A | N/A | REJECT (not fold-held) | 18 KB | Yes, but full-fit only |
| `nakagawaren0805/nllm-glm-logits-train` | N/A: GLM-5.3 / GLM-5.3-Flash token logprob/entropy/rank per row, no 18-class OOF | N/A | N/A | REJECT (not a classifier; exp140 likelihood null in cross-fit) | 9 MB | Yes |
| `lightningv08/.../qwen38-27b-gsq3` (Qwen3.8-27B NF4 GSQ3) | NONE: README states final weights use all official rows, NOT out-of-fold | (known contaminated family 0.82-0.93) | N/A | **REJECT CONTAMINATED** | 91 GB mirror | Yes, but invalid as leak-free signal |
| `jingjiehuang88/ntllm-wave7-a100-multidepth` | Has OOF probs and manifest, but members are DeBERTa/ModernBERT/Qwen2.5-0.5B | — | — | OUT OF SCOPE (not 27B/GLM) | 759 MB | Yes |

## Measured guard output (exp240, brochet CPU, command output reproduced)

`q38_27b_fz4`: full BA 0.4330300771, outer0 0.4489795918, corr 0.7866876374,
base gate 0.6927644356, with candidate 0.6912805469, gain -0.0014838887,
F1 true, F2 true, F3 false, `prefilter_pass_F1F2` true. Atomic save:
`/tmp/ntl/assets/outputs/q38_27b_fz4_oof_logits.npy` (388784 bytes).

`q27b_p2x`: full BA 0.6042456, outer0 0.6029685, corr 0.9385138, gain -0.0008010, F1 pass, F2 FAIL.
`q27b_p2x_s1`: full BA 0.5641735, outer0 0.5547310, corr 0.9255318, gain +0.0010775, F1 pass, F2 FAIL.
`glm9b_p4`: full BA 0.5871514, outer0 0.5918367, corr 0.9568078, gain +0.0001831, F1 pass, F2 FAIL.
`glm9b_p4_s1`: full BA 0.5467760, outer0 0.5677180, corr 0.9465691, gain -0.0003527, F1 pass, F2 FAIL.
All five variants satisfy F1 (no arithmetic contamination), so the blocker is F2/F3, not leakage.

## Artifacts written

- `assets/outputs/q38_27b_fz4_oof_logits.npy` (2699 x 18 float32 log-probabilities, project
  label order) — atomic temp-file plus `os.replace`, also mirrored on brochet.
- `assets/outputs/foldheld240_q38_27b_fz4_guard.json` (guard meta).
- Brochet: `/tmp/ntl/assets/outputs/foldheld240_<name>_guard.json` for all five tested variants.
- `tmp/audit27/` holds only small manifests/meta inspected (Kaggle CLI pulls); no model blob.

## Reproducibility / deployment note

Every halley candidate is a public dataset URI and is notebook-attachable (`dataset_sources`
in a Kaggle kernel). However, the current 18 OOF signals are TRAIN predictions and are absent
from the submitted kernel; a real LB gain still needs the full apex pipeline plus a new
fold-held backbone that clears F3. The 0.711 public kernel (areebbb) confirms the same
geometry: its own writeup states offline folds with 18-passage prompt groups inflated the
score, and its 27B member alone scores 0.642 on LB, below the current stack. No candidate
here supplies the missing orthogonal signal.

No submission, no kernel push, no `nbs/` edit, no secret touched. Brochet GPU left at
132 MiB used by another user (my jobs 0 MB); clean exit, no SIGSTOP.
