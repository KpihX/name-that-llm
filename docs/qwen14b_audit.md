# Qwen3-14B fold-held adapter variant audit

Date: 2026-11-21. Agent: autonomous researcher, host `roussette.polytechnique.fr` (RTX 3090 24 GB).
Scope: Kaggle **Name That LLM**. DSI window verified OPEN until 2026-11-23 07:45 UTC (`scripts/check_window.py`).
No `nbs/` edits, no Kaggle push/submission, no secrets handled. GPU released (132 MiB idle after runs).

## 1. Executive summary

**No new Qwen3-14B-Base adapter dataset with genuine fold-held-out metadata was found.** Every artifact with
auditable fold exclusion (`meta.json` fold id, `folds_v1.json`/`sealed_prompts`, nested `fold_plan.json` + OOF)
was already mined and evaluated earlier in this project:

- `zhuyu2/name-that-llm-ts-lora` (`ts14b_f0..f4`, `meta.json` `mode=fold`, fold=0..4) — **validated** (exp148/149, F1 0.6957, F2 0.746, gain +0.0248; integrated at w=0.45).
- `lightningv08/ntl-oof-q35-heads` — nested GroupKFold(5×3) on `prompt_id`, `fold_plan.json` + `oof_predictions.npz` — **rejected** (exp157: F1 0.5213 PASS, F2 0.7849 PASS, F3 −0.0216 FAIL).
- `halley1812/name-that-llm-artifacts` (HF) — 71 fold-verified OOF matrices incl. 14B e2/p9/p10/p2x/g1/h2/v1; centered rebuilds tested exps 186–219 (e2/p9 additive, rest not).
- `kokatrn/ntl-qwen3-14b-stage2-weights` — 5 fold trainables, F1 0.5343, integrated exps 200–206.
- `prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters` — the only dataset with explicit `folds_v1.json` (`sealed_prompts`) + `oof/*.npy`, but it is **8B**, already represented in the gate.

Everything else is either a full-train single fit (contaminated by construction) or a fold-NAMED family with no
fold metadata at all. The untested 14B fold-named family — dhruv's `q14v5_f*` / `ts_q3b14_f*` — was audited
below with the blocking F1/F2 prefilter. **Verdict: no candidate qualifies, no OOF logits extracted.**
The dhruv family is ineligible (zero fold provenance), and every `plain` readout fails F1 hard (0.753–0.824),
matching the contamination signature of its `ll8v5_f*` siblings (exp143 outer0 0.8200).

## 2. Candidate table

F1 = accuracy on the 539 prompt-disjoint `outer0` rows (leak-free reference 0.4838; hard reject at >= 0.75).
F2 = Pearson correlation to the exp148 9-signal active gate, z-scored candidate vs raw gate, on the same rows
(reject at >= 0.88). Full numbers: `assets/outputs/qwen14b_audit_guard_meta.json`.

| Candidate | Fold metadata | F1 outer0 (best readout) | F2 corr | Size | Attachable? | Verdict |
|---|---|---:|---:|---|---|---|
| `dhruvtibarewal/nlm-l24-adapters-v5` `q14v5_f0..f4` | **None** — `_f0..f4` suffix only; no `meta.json`, manifest, `sealed_prompts` or OOF. Adapter config: Qwen3-14B-Base, r16/α32, 7 projections; `heads.pt` = 8×LayerNorm + plain/centered heads (18×40960). Correct label order = alphabetical (verified against exp120/143 loader, which applies dhruv heads with **no permutation**). | **0.7681 centered / 0.8237 plain** (documented config A: layers [2,4,6,8,12,16,20,24], max_len 384) — **F1 FAIL** | 0.816 (centered) / 0.939 (plain, F2 FAIL) | 173 MB adapter + 5.9 MB heads per fold (~900 MB all folds); base model separate | **Yes** — both dhruv datasets already in `nbs/kernel-metadata.json` dataset_sources | **REJECT** — F1 hard fail (contamination), no fold metadata |
| `dhruvtibarewal/nlm-l24-adapters` `ts_q3b14_f0..f4` (+ `heads/q3_14b4x.npz`) | **None** — same folder-suffix-only pattern; older v7 export. Same adapter/head geometry. | **0.5807 centered / 0.7774 plain** (likely config A) — centered F1 PASS, plain **F1 FAIL** | 0.814 centered / 0.953 plain (F2 FAIL) | 173 MB + 5.9 MB per fold, dataset 3.73 GB | **Yes** — already in dataset_sources | **REJECT (ineligible)** — passes F1/F2 only on centered, but zero fold provenance + plain F1 fail; no safe OOF possible |
| `nuridudak/ntl-q14-lora-v5d-aug` | `meta.json` present: keep27, layers [2,4,6,8,9,13,17,22,27], max_len 447, labels — **no fold id, no sealed prompts, no OOF**; single adapter. Earlier v1/v4 cards explicitly "stage 2 full official train, 2 epochs". | n/a | n/a | 166 MB | Technically yes, but not in current dataset_sources | **REJECT** — no fold metadata + documented full-train contamination (tmp/155) |
| `sadamtorres/nam-that-llm-artifacts` (2026-11-20, newest hit) | `fold0..4_adapter_config.json` + safetensors; config `base_model_name_or_path=/content/qwen3-emb-8b` → **Qwen3-Embedding-8B**, plus `gemma4_12b_fold*`. | n/a | n/a | 1.97 GB | No need | **REJECT** — wrong backbone (8B embedding / Gemma4-12B), not Qwen3-14B |
| `rudrabhaskar/name-that-llm-qwen-fusion-heads` | Frozen Qwen3-14B (40 layers), 10-layer features [2,4,6,8,10,12,16,24,32,40], centered/project/joint readouts in 68 MB `qwen_heads.joblib`; OOF-reused-across-meta-folds (author's own limitation), **not fold-held adapters**, no OOF matrix shipped. `train_sha256` matches ours. | n/a | n/a | 92 MB | Dataset small, but inference asserts **2×T4** | **REJECT for this task** — no fold-held adapter, not single-GPU portable |
| `prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters` | `adapters/MANIFEST.json` (kind/seed/fold), `folds_v1.json` (**sealed_prompts** + primary fold prompts), `q8b_L24_ctr/fold{0..4}/meta.json`, `oof/*.npy` — best fold provenance found. | n/a | n/a | 1.35 GB | Already in gate | **REFERENCE ONLY** — 8B, not 14B |
| `petertony25/ntl-e17-r3`, `ntl-native-q8-multidepth-fold-0679` | GroupKFold(5) manifests / `calibration/fold{k}.json` — real fold metadata. | n/a | n/a | small | Would need new dataset_source | **OUT OF SCOPE** — 8B frozen-probe, not 14B |
| `maxz411/Qwen3-14B-packreadout-lmhead` (HF) | No NTL fold metadata; created 2026-09-23, before competition start. | n/a | n/a | small | n/a | **REJECT** — unrelated to NTL |

Already tested (do not re-run): `zhuyu2` TS14B, `lightningv08` q35, halley 14B variants, `kokatrn`,
`nuridudak` v1/v4, `nishantdahal` / `swaroopmeher` full fits, `shadowes`, `ll8v5_f*`, TS14B plain.
Sources: `docs/STATE.md` §§3, 4, 7, 26–27; `tmp/155_candidate_adapter_mining.md`.

## 3. Prefilter execution detail

**Tooling:** roussette `/tmp/ntl/venvC` (torch 2.6.0+cu124, peft 0.22.0, transformers 5.23.0);
`Qwen/Qwen3-14B-Base` 28 GB downloaded from HF to `/tmp/ntl/base_hf` (home NFS quota full → all caches on local
NVMe `/tmp`); 173 MB adapters + 5.9 MB heads copied from Kaggle; scripts in
`tmp/q14b_audit_meta/{prefilter_q14.py,compute_f2.py}`; logs on roussette `/tmp/ntl/*_prefilter.log`.

**Config disambiguation (important):** the dhruv datasets ship no `meta.json`. Two candidate geometries were
tested per family — A = layers [2,4,6,8,12,16,20,24], max_len 384 (documented for the q14v5 gaussian-mirror
artifact, tmp/155); B = layers [2,4,6,9,13,17,22,27], max_len 447 (nishant source config reused by public
notebooks). Labels are **alphabetical** (`CLASSES`), confirmed by exp120/143 which apply dhruv heads without
permutation. A first run with the source-family label order produced near-chance 0.156 and was discarded as a
loader bug, not a result.

| Config | q14v5_f0 centered / plain | ts_q3b14_f0 centered / plain |
|---|---:|---:|
| A: [2,4,6,8,12,16,20,24], maxlen 384 | 0.7681 / 0.8237 | 0.5807 / 0.7774 |
| B: [2,4,6,9,13,17,22,27], maxlen 447 | 0.7291 / 0.8015 | 0.6048 / 0.7532 |

Both readouts are higher under A for q14v5 → A is its likely true geometry; A gives centered F1 = 0.7681,
**above the 0.75 hard reject** → immediate REJECT per exp143 rule. For ts_q3b14 the two configs are close;
under the likely A geometry, centered F1 = 0.5807 / F2 = 0.8139 (numeric PASS), plain F1 = 0.7774 (FAIL).

**Contamination diagnostic:** scoring the full 2699 rows with `ts_q3b14_f0` (config A) gave centered
outer0 = 0.5807 vs rest = 0.5491, plain outer0 = 0.7774 vs rest = 0.7880 — no outer0-specific memorization,
so the high plain score is the known "plain readout leaks geometry" effect (exp150/151), not a clean-vs-dirty
discriminator. Still, the absence of any fold manifest makes it impossible to know which rows this adapter
was trained on, so no 5-fold OOF can be assembled safely. **`assets/outputs/qwen14b_variant_oof.npy` was
therefore NOT created** — writing a 539-row partial file under that name would be misleading.

## 4. Conclusion

- All genuinely fold-documented Qwen3-14B artifacts are already in the project gate; the audit found **no new
  fold-held 14B variant** on Kaggle or HuggingFace as of 2026-11-21.
- The two untested fold-named 14B families were prefiltered: `q14v5_f*` fails F1 hard on its documented geometry;
  `ts_q3b14_f*` has no fold metadata and fails F1 on the plain readout, so it is ineligible for OOF extraction.
- No signal promoted, no OOF file written, no notebook/submission touched. Gate remains unchanged (in-fold
  k=2 plain-argmax 0.7754 with the prompt-variance caveat of STATE §§29–31; real LB 0.696).
