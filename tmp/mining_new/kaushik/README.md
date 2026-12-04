# NTL honest OOF for the public L24 readers (q14v5 / q8v5 / ll8v5)

True out-of-fold log-probabilities, on the 2,699 official train passages, of the three 5-fold LoRA readers from
the public dataset `dhruvtibarewal/nlm-l24-adapters-v5` (MIT) that carry most of the Stage-1 weight in the
top public notebooks (hand weights 3/2/1).

Files: `oof_dump_<reader>.npz` with
- `lp`  float32 (5, 2699, 18): log-probs of fold adapter k on every train row (plain head)
- `ids` train ids (train.csv order), `labels` the 18 class names (column order), `folds_done` = 5

Each prompt's held-out fold = the fold adapter that fits that prompt worst (clear gap in every case; see the
companion notebook). Taking that fold per row gives the honest OOF matrix. No passage text or labels are included.

Produced by `ntl_oof_dump.py` (Kaggle T4, internet off, competition data + the public adapters + public
Qwen3-8B/14B-Base and Llama-3.1-8B base weights). Companion notebook:
kaushikkaushik/ntl-honest-oof-and-prompt-grouped-cv. Licence: Apache-2.0.
