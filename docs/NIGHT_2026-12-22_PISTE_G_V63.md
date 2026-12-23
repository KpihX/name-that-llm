# Night 2026-12-22/23 — gate piste F FAIL, gate piste G PASS (granite), v63 commit-run timeout

## Gate piste F (LoRA other-family, 20 folds from 2026-12-21)
Pre-declared dual gate (delta k2 >= +0.005 and >=4/5 vs deployed proxy AND vs exp2):
FAIL everywhere. Proxy k2 0.6819, exp2 k2 0.6903. mistral +0.0030/-0.0016,
granite +0.0036/-0.0020, phi +0.0041/-0.0008, smollm +0.0030/-0.0036,
ens_all +0.0059/-0.0027. PRIMARY_PASS_ARMS []. Track closed, no submission.

## Piste G (frozen extraction + ridge, pre-declared before results)
Frozen mean-pool 9 layers, ridge concat-pool alpha=30 class-balanced,
per-fold standardisation, cross-fit k2 fresh48 base 70000.
PRIMARY PASS: granite_concat vs proxy +0.0107 4/5, vs exp2 +0.0057 5/5
(first dual pass of any track). Fixed w=0.05 fresh seeds vs exp2:
+0.0058/+0.0055/+0.0046 (bases 70000/80000/90000).
mistral/phi/smollm/ens_all FAIL dual gate. Centred variant exploratory only.

## Candidate v63
v51 verbatim + frozen granite-3.3-8b-base int8 stage (last layer fp32;
fp16 overflows on final layer), 5-fold ridge ensemble, final cell
exp2 weights 0.05/0.16 + 0.05*normz(granite), guard 15%, cap 8.05 h.
Private dataset ivannkamdem/ntl-granite-frozen (base + ridge npz).
Preflight calibration ALLOWED. Kernel v50 pushed 2026-12-22 evening.

## Outcome at 2026-12-23 07:30 close
Kernel v50 COMPLETE; commit-run reports: reader status=failed codes=[timeout]
(FAST_COMMIT budget 1800 s exhausted; worker output tail shows weights
loading only), blend status=skipped (no granite shard logits).
NOT submitted: submitting would duplicate the prior submission.
Watcher died after 20:55 heartbeat; caught at morning close.
Kaggle unchanged: latest v62 ref 60134127 public 0.682, best v8 0.696.
X machines verified clean 07:28 CET (portugal/quetzal/carrelet/requin/
mouette/bengali/silure: no Muse process; busy GPUs are other students).

## Next window
Diagnose granite worker startup time on Kaggle single T4 (CPU quantisation
loop is the prime suspect vs quetzal A5000 validation 47 s/539 rows),
fix (e.g. pre-quantised weights in dataset, GPU-side quantisation, or
larger FAST budget only if hidden budget truly allows), re-push,
require reader=done AND blend=applied in commit run, submit directly.
Campus closure 24 Dec-3 Jan (library); X SSH access in that period
unconfirmed - night of 23/24 may be the last certain window.
