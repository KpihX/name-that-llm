# Notebook Quality Audit & Inventory (`nbs/`)

This document classifies all notebooks in the repository according to their **real verified benchmark value**, verified Leaderboard (LB) score, and warns against historical pitfalls.

---

## 1. Operational Reference (CANONICAL BENCHMARK)

### 🏆 `nbs/Name_That_LLM.ipynb` (234 KB — APEX v8)
- **Role**: Master operational notebook for the project.
- **Verified Public LB Score**: **0.696** (submission ref `58520656`, 2026-11-18, `SubmissionStatus.COMPLETE`).
- **Content**: Full APEX v8 pipeline (SOTA dual-SVC residual refinement, multi-view feature extractors, robust post-processing).
- **Golden Rule**: **ALL FUTURE SUBMISSIONS MUST RESTART FROM THIS NOTEBOOK.**
  - When integrating a newly validated signal (e.g. TS14B with weight 0.45), inject the head or OOF logits directly into this carnet in an A/B test. Never replace this carnet with a stripped-down minimal script.

---

## 2. Invalid or Misleading Notebooks (DO NOT SUBMIT)

### ⛔ `nbs/submit_v9/solution.ipynb` (8.6 KB — v10 Minimal)
- **Verified Public LB Score**: **0.435** (submission ref `58551925`, 2026-11-19).
- **Severe Drop of -0.261** compared to v8!
- **Root Cause**: Replaced the 234 KB APEX pipeline with a minimal 7-cell notebook (LoRA Center + Hungarian isolated). The rumored "torchao workaround" was not the differentiator (both notebooks contained it); the collapse was caused by amputating 95% of the APEX pipeline.
- **Status**: **ARCHIVED / FORBIDDEN FOR SUBMISSION.**

### ⛔ `nbs/Name_That_LLM_CrossSplit_Top3.ipynb` (8.3 KB)
- **Reported Score**: 0.782 locally (factorial artifact).
- **Invalidation Cause**: Relies on full-18 Hungarian matching (18 models per prompt). On the hidden Kaggle test set, prompts contain only 1 to 3 passages (k=1..3): the full Hungarian gain (+0.133) collapses to +0.004 on k=2 and 0 on k=1.
- **Status**: **NOT REPRODUCIBLE ON TEST DISTRIBUTION.**

### ⛔ `nbs/Name_That_LLM_Top3_Validation.ipynb` (11.3 KB)
- **Reported Score**: 0.770 locally (factorial artifact).
- **Invalidation Cause**: Identical full-18 Hungarian validation artifact as above.

---

## 3. Working Drafts (`tmp/`)

- `tmp/Name_That_LLM_calibrated_draft.ipynb` (24 KB): Draft exploration of logistic recalibration (exp 24).
- `name-that-llm.ipynb` (root, 7.4 KB): Local copy of the minimal v10 stub. Do not submit.
