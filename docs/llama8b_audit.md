# Llama-3.1-8B / Llama-3-8B fold-held adapter audit

**Date:** 2026-11-21 · **Agent:** autonomous research subagent · **GPU host:** gardon.polytechnique.fr (RTX 3090 24 GB, verified free)
**DSI window:** verified open via `scripts/check_window.py` (next boundary 2026-11-23 07:45 UTC).
**Scope:** search for OTHER Llama-3.1-8B / Llama-3-8B fold-held adapters with documented fold metadata, beyond the already-mined families (halley LOO/group rebuilds in STATE §12; ll8v5 folded adapters rejected in the project guard log). No `nbs/` edits, no submissions, no secrets touched.

## 1. Blocking protocol (F1 / F2)

Consistent with `tmp/153_outer0_prefilter.py` (outer0 leak check) and `tmp/138_audit_remaining_oof.py`, `tmp/143_llama_plain_score.py` (F2 guard):

- **F1** — argmax accuracy on the 539 prompt-disjoint `outer0` rows must be `< 0.75` (leak-free reference **0.4838**, exp62). Any candidate with F1 >= 0.75 is rejected immediately as contaminated.
- **F2** — absolute row-wise correlation of z-scored logits to the active 8-signal k=2 gate base (`U .021, C24 .203, MIS .140, MB .105, L3 .117, Q14 .038, Q8 .173, LGB .093`) must be `< 0.88` (additivity). For the antopil candidate, which IS the gate's L3 signal, F2 is computed against a non-circular base with L3 removed and renormalized; the circular full-gate correlation is also recorded.
- Halley OOF arrays use the **HALLEY** label order and were permuted to the canonical CLASSES order via `HALLEY.index(c)` (exp186 `load_hal`). Without this permutation the same array scores BA 0.16 and would be misread as a (false) F1/F2 survivor.
- Weights and outer0 row ids are from the local project; no GPU is needed (ready-made OOF logits and cached features). Full numbers: `assets/outputs/llama8b_prefilter_meta.json`.

## 2. Search coverage

- **Kaggle datasets API** (`kaggle datasets list -s ...`): `ntl llama fold`, `name that llm llama 8b oof`, `llama fold adapter`, `llama3 lora ntl`, `name-that-llm llama`, `ntl oof llama`, `llama 3.1 8b fold`, `ntl llama31`, `name that llm llama31`, `llama8b oof name that llm`, `ntl fold held adapter`, `ntl adapter fold`. Only a small, stable set of Llama-tagged NTL datasets exists.
- **Hugging Face API** (models + datasets search): `ntl llama`, `name-that-llm llama`, `ntl llama31`, `llama name that llm`. Results were unrelated (e.g. `ntlfi/*` RL runs) — no NTL Llama fold adapter found on HF.
- **Web** (`exa answer/search`, `web search`, `web capabilities`): surfaced only the known Kaggle datasets and the yauwes SOTA-artifacts repo (Qwen-centric). No new fold-held Llama adapter with documented fold metadata appeared.
- **File-level inspection** (`kaggle datasets files <ref>`) of the promising refs, plus local asset trees (`halley_llama8b_local`, `halley_oof`, `oof_mirror`, `new_oof2`) and prior scripts (exps 119/120/138/143/186/214/215).

## 3. Results table

| Candidate | Fold metadata | F1 (outer0 < 0.75) | F2 (abs corr < 0.88) | Size | Attachable? | Verdict |
|---|---|---|---:|---:|---|---|
| `dhruvtibarewal/nlm-l24-adapters-v5` `ll8v5_f0..f4` (folded Llama-3.1-8B) | fold-named adapters f0-f4; exp119 fold matrix (noisy, non-bijection) | **0.8200 FAIL** (exp143; +0.34 vs ref) | **0.9437 FAIL** | 6 x 126 MB adapters + 5 MB heads | Yes (adapter+head+Llama-3.1-8B base in kernel) | **REJECT — contaminated.** Fold labels do not actually hold out outer0 |
| `alexchilton/ntl-ts-llama31-8b` (two-stage Llama-3.1-8B) | **NONE** — `meta.json` has cfg/labels only; no `fold`, `sealed_prompts`, or `oof`; 3-row `anchor_features.npz` (stub) | N/A (not eligible) | N/A | 116 MB (adapter 120 MB + head 5 MB) | Yes mechanically, but no leak-free claim possible | **REJECT — not fold-held.** Full-pool fit likely; cannot certify outer0 exclusion |
| `clustifier/ntl-candidate-v12-adapters` (Llama3.1 LoRA v12) | **NONE** — only `peft_lora/*` + `tokattn_head.pt` + tokenizer; no meta.json | N/A | N/A | 55 MB | Partial (adapter+head+tokenizer; no fold split) | **REJECT — not fold-held** |
| `antopil/ntl-oof-anto-pil` `oof_llama3_8b_lora.csv` | `fold` 0-4 + `prompt_id` columns, 2699 rows | 0.6178 PASS | **0.9044 FAIL** (non-circular, L3 removed; 0.9289 circular) | 366 KB CSV | Train OOF only; underlying adapter not published | **REJECT — redundant.** Already integrated as gate signal L3 (weight 0.117) |
| `halley_oof/pub_ll8v5.npy` (llama8b plain OOF) | 5-fold prompt-disjoint OOF rebuild | 0.6178 PASS | 0.5927 PASS | 194 KB | Conditional (needs adapter+base in kernel) | **CONDITIONAL PASS** — extracted (see §5); weak standalone BA 0.5987 |
| `halley` llama8b centered **LOO** / **group** rebuilds (STATE §12) | 5-fold prompt-disjoint rebuild | 0.6827 / 0.6846 PASS | 0.5610 / 0.5662 PASS | 194 KB each | Conditional | **NOT NEW** — already stacked as `lo`/`lg`; exp214/215 found no canonical gain |
| `halley` llama8b plain OOF (mirror) | 5-fold rebuild | 0.6289 PASS | 0.6219 PASS | 194 KB | Conditional | NOT NEW — weaker variant of the same family |

Full BA (canonical argmax over all 2699) for context: antopil 0.5968, halley pub_ll8v5 0.5987, halley centered LOO 0.6709, centered group 0.6717, plain 0.5946, exp143 folded plain 0.8266 (contaminated). Reference leak-free outer0 = 0.4838.

## 4. Interpretation

1. **No genuinely NEW fold-held Llama adapter exists in the public Kaggle/HF surface.** Every artifact that carries fold metadata is either (a) already mined (`antopil` = L3, halley LOO/group = `lo`/`lg`), or (b) demonstrably contaminated (ll8v5 folded adapters, outer0 0.8200 — the exp119 held-out matrix was wrong), or (c) a full-fit adapter with no fold metadata that cannot be certified leak-free (`alexchilton`, `clustifier`).
2. The F2 test is what kills `antopil`: it is clean but 0.90-correlated with the gate even after removing its own L3 component, i.e. it adds no new decision information.
3. The halley family is orthogonal (corr ~0.56-0.62) and passes F1, but its centered rebuilds were already shown not to move the canonical gate (STATE §12, exps 214/215). Its plain variant has BA ~0.60 — far below the ~0.70 backbone needed to matter.
4. "Attachable" is a hardware/asset question, not a proof of value: even the clean Llama signals require shipping a Llama-3.1-8B base plus adapter into the Kaggle kernel, and the weak BA makes that unlikely to close the 0.765 gap.

## 5. Extraction record (conditional instruction)

The conditional "if PASSES, extract OOF logits" is satisfied by `halley_oof/pub_ll8v5.npy` (F1 0.6178 PASS, F2 0.5927 PASS, not already a named gate signal). Extracted **atomically** (temp file + `os.replace`):

- `assets/outputs/llama8b_new_oof.npy` — shape `(2699, 18)` float32, all finite, canonical CLASSES column order, train.csv row order. Readback verified.
- `assets/outputs/llama8b_new_oof_meta.json` — provenance, permutation, guard numbers, and caveat.
- `assets/outputs/llama8b_prefilter_meta.json` — all F1/F2 numbers in §3.

**Caveat:** this is a weak (~0.599 BA) member of an already-mined family. The extraction fulfills the mechanical instruction and gives the parent agent a clean, aligned array to test if desired; it is **not** evidence of top-3 attainment and should not be cited as such.

## 6. Verdict

**New Llama-3.1-8B / Llama-3-8B signal family: no viable addition found.** Candidates with fold metadata are either contaminated (ll8v5 folded), redundant (antopil L3), or already mined (halley LOO/group). Candidates without fold metadata cannot be certified leak-free and were rejected at the eligibility gate. No `nbs/` change, no submission, no secrets. DSI window remains open; gardon GPU untouched.
