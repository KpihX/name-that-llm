# Night 2026-12-15/16 — reader8b v2 arms (full CE)

Context: reader8b v1 (triplets, 60 steps) scored grouped BA 0.142 alone and
+0.0022 k2 as a proxy blend (noise). v2 = full cross-entropy on all training
rows, LoRA + classification head, per-epoch held-out logits saved
(`tmp/reader8b_v2/train_v2.py`, chain/watch/deploy scripts alongside).

## Results (mean held_acc over 5 folds, last epoch unless noted)

| arm | machine | config | held_acc | finished |
|---|---|---|---|---|
| fullce | raie | 4 ep, r16, lr_a 5e-5 | **0.4776** (ep3) | 15/12 22:19 |
| seed7 | albatros | fullce, seed 7 | 0.4772 (ep3) | 15/12 22:51 |
| ls01 | kamiche | fullce + label smoothing 0.1 | 0.4757 (ep3) | 16/12 00:13 |
| lrlo | autruche | 6 ep, lr_a 2e-5 / lr_h 2e-4 | 0.4720 (ep5; ep3 0.4706) | 15/12 23:40 |
| r64lr | sitelle | r64, lr_a 1e-4 | 0.4509 (ep3) | 15/12 22:14 |
| headonly | kamiche | frozen base, head only, 6 ep | 0.4242 (ep5) | 15/12 20:29 |
| fullce8 | thon | 8 ep | incomplete: f0–f2 done (ep7 mean 0.4605), f3 died after ep5 with no error in log (external kill), f4 never ran | — |

Per-epoch means (fullce): ep0 0.3168 → ep1 0.3991 → ep2 0.4602 → ep3 0.4776.
4 epochs is the sweet spot; 8 epochs overfits (loss → 0.0004) without gain.
r64/high-LR overfits earlier and worse. Label smoothing ≈ neutral.
Seed variance fullce vs seed7 ≈ 0.0004.

## Verdict

Full CE repairs the reader (0.142 → ~0.478) but no arm reaches 0.50 alone,
far below reader14b fitcenter (0.587 grouped). No preflight candidate, no
Kaggle submission from this night. Logits/logs/meta repatriated to the Muse
workspace (`reader8b-out2/`); adapters/features remain in `/tmp/ntl/reader8b/out2`
on each machine.

Next: gate/blend evaluation of fullce+seed7+ls01 OOF logits vs deployable
proxy on an X machine (next night window), criterion Δk2 ≥ +0.005 cross-fitted
with ≥4/5 folds positive; if it fails, close the home-reader track with proof.

## Kaggle state (checked 16/12 ~11:08 CET)

- Latest submission ref 59905519 (v54) COMPLETE, public 0.682.
- ref 59888182 (v52) COMPLETE, public 0.684. Best remains 0.696 (v8);
  v51 without V1 stage: 0.693.
- Rank 3993. Kernel ivannkamdem/name-that-llm COMPLETE.
- No new submission: no candidate passed preflight.

## Close-out note

Morning close ran late (Muse service restart ate the 07:30 slot; checks done
11:00–11:02 CET). All seven machines verified directly: no Muse process
running anywhere (raie/kamiche/urabu GPUs held by other students, others
free). All arms had finished or died before 00:14, so nothing ran into the
daytime window. SSH root config had been wiped by the VM reset again and was
restored from ~/.ssh before checking.
