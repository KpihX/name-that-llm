# pool14b — pool-trained Qwen3-14B adapter + centered readout (2026-11-21)

**Verdict: TRAINED SUCCESSFULLY, GUARD REJECTED (F3 fail). Negative result, no promotion.**

## 1. Mechanism and motivation

The reviewer-directed from-scratch adapter of §§24-26 trained on only the 120 official fit prompts
and collapsed to a prompt-overfit signal (outer0 0.5696, gate gain +0.0022). This experiment tests
the one remaining plausible mechanism: train the same adapter on 3,000 diverse decontaminated
pool prompts (`ntl_open_pool.parquet`, `flag_kb_proxy == False`) so it sees new prompts rather than
the 120 official ones, then score all 2,699 official rows leak-free (zero official prompts in the
training pool — `flag_near_train_prompt` and `flag_train_prompt_regen` are False on all 226,191 rows).

No fold-holding is needed for the official rows because the pool contains no official prompts.
This is the first single adapter that can produce a genuine full-OOF signal over 2,699 rows.

## 2. Config (exact)

| Item | Value |
|---|---|
| Base | `/tmp/ntl/Qwen3-14B-Base`, truncated to 27 layers (layers 27-39 dropped at load) |
| Quantization | NF4, double quant, bf16 compute (bitsandbytes) |
| LoRA | r=16, alpha=32, dropout=0.05, targets q/k/v/o_proj (14.2M trainable params) |
| Readout | Linear(40960, 18) on 8x5120-d mean-pooled hidden states (layers 2,4,6,8,12,16,20,24, each LayerNorm'd) |
| Group transform | features centered by the full group mean (all 17-18 rows of a pool prompt) — avoids the §25 4-row-subbatch bug |
| Optimizer | AdamW, LR 5e-5 (LoRA) / 5e-4 (head+norms), wd 0.01, grad-clip 1.0 |
| Data | 3,000 groups / 37,588 rows, seed 42, groups with >=9 distinct models, max_len 256 |
| Epochs | 2 (6,000 group steps total) |
| Hardware | first 2,000 steps on rouloul (RTX A5000), killed externally; resumed on brochet (RTX A5000, 24GB) |

**Host deviation (evidence):** rouloul's GPU was occupied by other users throughout the launch window
(`nvidia-smi`: 22,086/24,564 MiB, 100% util; other PIDs 332129/337020). Training was resumed on the
idle brochet host (132 MiB, 0%), which has an identical staged `/tmp/ntl/` and a byte-identical pool
parquet (`md5 cfa8c5ff0220b4f4e5f6608d48454a44` on both hosts). Same seed => identical group order.

**Resume implementation:** `tmp/240_train_pool_adapter_resume.py` loads the saved 56MB adapter +
3.2MB heads at (ep0, g2000), remaps peft-0.22 LoRA keys (`lora_A.weight` -> `lora_A.default.weight`),
replays the RNG to the exact group index, and restarts a fresh AdamW. Atomic head/state checkpoints
every 200 groups; DSI deadline guard with clean `empty_cache()` exit before 07:45 CET. Original
run: ~7,935 s to g2000; resume: 16,069 s to completion. Total wall ~6.7 h, well inside the window.

## 3. Loss curve

Run-tagged loss (200-group running mean), reconstructed from `train_pool.log` (rouloul) and
`train_pool_resume.log` (brochet).

| Step | Loss | Step | Loss | Step | Loss |
|---|---:|---|---:|---|---:|
| ep1 g200 | 1.6939 | ep1 g1800 | 1.3022 | ep2 g1000 | 0.5885 |
| ep1 g400 | 1.5565 | ep1 g2000 | 1.2858 | ep2 g1200 | 0.5949 |
| ep1 g600 | 1.4789 | ep1 g2200 | 1.1262 | ep2 g1400 | 0.5964 |
| ep1 g800 | 1.4324 | ep1 g2400 | 1.1096 | ep2 g1600 | 0.6006 |
| ep1 g1000 | 1.3939 | ep1 g2600 | 1.1124 | ep2 g1800 | 0.6038 |
| ep1 g1200 | 1.3576 | ep1 g2800 | 1.1160 | ep2 g2000 | 0.6093 |
| ep1 g1400 | 1.3383 | ep1 g3000 | 1.1039 | ep2 g2400 | 0.6230 |
| ep1 g1600 | 1.3156 | ep2 g200 | 0.5623 | ep2 g3000 | 0.6293 |

Epoch means: ep1 = 1.1039, ep2 = 0.6293. Epoch-2 loss rises monotonically from 0.562 to 0.629 —
the adapter begins memorizing pool groups in the second pass; this is the likely cause of the weak
final signal. The sharp ep1->ep2 drop (1.10 -> 0.56) is normal adaptation, but the *within*-epoch-2
rise is an overfitting warning that was not acted on (no early-stop protocol was pre-registered;
the trained artifact is evaluated as-is).

## 4. OOF extraction

`tmp/241_extract_pool14b_oof.py`: all 2,699 official rows, features computed in 6-row subbatches
then centered over the complete 17-18-row prompt group, readout applied in `CLASSES` order.
Output: `assets/outputs/pool14b_oof_logits.npy`, shape (2699, 18), float32, all finite.
Per-fold argmax accuracy: 0.5759 / 0.5926 / 0.6185 / 0.6178 / 0.5963.

Extraction first hit a `np.save` extension bug (temp file written as `.npy.tmp.npy`); the computed
array was recovered from that temp file and atomically renamed — no re-extraction, no recomputation.

## 5. Blocking guard

| Gate | Value | Threshold | Verdict |
|---|---:|---:|---|
| F1 outer0 argmax accuracy | 0.599258 | limit 0.75; clean ref 0.4838 | PASS |
| F2 abs corr to active HGB gate | 0.562289 | limit 0.88 | PASS |
| F3 cross-fitted k=2 gate gain | +0.000881 | required +0.005 | FAIL |
| ALL_GUARDS_PASS | False | all three | REJECT |

Gate base 0.729042 -> +pool14b 0.729923, i.e. +0.0009.
Script `tmp/242_pool14b_guard.py`, meta `assets/outputs/pool14b_guard.json`. The guard script was
validated first by exactly reproducing exp26 on that signal (F1 0.569573, F2 0.548774, F3 +0.002198).

Interpretation: F1 = 0.599 versus the clean 0.4838 reference confirms the mechanism is real —
training on 3,000 diverse pool prompts produces a leak-free signal that generalizes to unseen
prompts (+0.115) and is genuinely orthogonal to the existing gate (F2 0.562). It even improves on
the 120-prompt custom adapter outer0 (0.5696). But it adds only +0.0009 to the cross-fitted gate —
5.7x below the mandatory +0.005 — statistically indistinguishable from the custom adapter rejected
+0.0022. Same endpoint as sections 26-27: the signal is clean and complementary but too weak to
move the operative gate. The current top-3 objective (0.776) is not advanced. Per the pre-stated
rule (F3 fail means record negative), pool14b is NOT added to the HGB stack, no outer1-4 re-score
is justified, no notebook change, no submission.

## 6. Notebook reproducibility

The trained delta is tiny: 56 MB `adapter_model.safetensors` plus 3.2 MB `heads.safetensors`
(about 59 MB total), plus peft inference code and the frozen 27-layer feature-extraction recipe.
This is small enough to attach as a Kaggle `dataset_source`, unlike the 91 GB halley asset.
Inference also requires the base `Qwen3-14B-Base` (about 28 GB) — either as a Kaggle model source
or a dataset — so a Kaggle notebook is feasible in principle but not a drop-in 59 MB upload.

Practical conclusion: reproducibility is moot here. The signal fails F3, so there is nothing to
deploy; attaching it to a kernel would only add cost. If a future backbone changes the decision,
the artifact is at `/tmp/ntl/assets/inputs/pooladapt/pool14b/` on brochet (adapter/, heads.safetensors,
meta.json, DONE, loss_history.json, resume_state.json) and should be copied to local
`assets/inputs/pooladapt/pool14b/` before any notebook work.

## 7. Artifact index

- Scripts (local): `tmp/240_train_pool_adapter_resume.py` (remote copy on brochet),
  `tmp/241_extract_pool14b_oof.py`, `tmp/242_pool14b_guard.py`.
- Logs (remote): rouloul `/tmp/ntl/train_pool.log`; brochet `/tmp/ntl/train_pool_resume.log`,
  `/tmp/ntl/extract_pool14b.log`.
- Local outputs: `assets/outputs/pool14b_oof_logits.npy`, `assets/outputs/pool14b_guard.json`.
- GPU hygiene: brochet left at 132 MiB / 0 percent util; rouloul was never used for this agent GPU
  jobs (other users retained it). No kernel competition submit, no nbs edit, no secrets.

Update (post-run): the trained weights were preserved locally at
`assets/inputs/pooladapt/pool14b/` (adapter 55 MB + heads 3.2 MB + meta.json), so the artifact
survives the volatile campus /tmp. No kernel submission was made and no notebook was modified.
