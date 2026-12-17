# Night 2026-12-16/17 — reader v3 (4 arms x 5 folds), gate v2 FAIL, HGB nested audit

Window Wed 18:10 → Thu 07:45 CET. Morning close executed late (~12:16 CET)
after the Muse service restarted during the first SSH checks; all jobs had
already finished or died the previous evening (latest finish 00:50), so
nothing ran during the day. All 21 machines checked sequentially: no Muse
process anywhere, GPU 0 % / 95–147 MiB on every host.

## Gate reader v2 (atlas CPU) — FAIL, reader8b v2 closed as additive signal

- Deployable proxy k2 fresh48: 0.68297.
- ens3 (fullce+seed7+ls01) alone grouped BA 0.4793 / k2 0.4904;
  cross-fitted blend Δk2 −0.0018 (2/5 folds) FAIL.
- ens6 alone 0.4886, blend −0.0002 FAIL.
- Joint FAM/GLM/reader cross-fit selects w_reader=0 on all 5 folds.
- Only lrlo_last2 nominally passes (+0.0053, 5/5) among 22 variants =
  cherry-pick risk, not a candidate.
- Fixed exp.2 cell (FAM/GLM weight tuning): k2 0.69159, Δ +0.0086 vs proxy —
  same family as v47–v51 whose CV gains did not transfer to the LB
  (0.691–0.693 < v8 0.696): no submission on that basis alone.

## HGB nested audit (exp.3, atlas CPU) — below criterion

Nested grouped BA 0.6687, fixed (200,31) 0.6694; criterion outer ≥ 0.70
not reached. Cross-fitted proxy blend w=0.2: grouped BA 0.7206 vs proxy
0.6794 (Δ +0.0412), but the plus3 signals are not deployable at test time
as-is → not a candidate, same caveat as exp.2.

## Reader v3 arms — held_acc at ep3 (4 epochs, 1 fold/machine)

| arm | f0 | f1 | f2 | f3 | f4 | mean |
|---|---|---|---|---|---|---|
| q14b Qwen3-14B 4-bit nf4 BS=4 | 0.4796 | 0.5056 | — | 0.4842 | 0.4241 | 0.4734 (4/5) |
| llama Llama-3.1-8B | 0.4481 | 0.4759 | 0.4981 | 0.4787 | 0.4741 | 0.4750 (5/5) |
| seed123 Qwen3-8B fullce seed 123 | 0.4593 | 0.5019 | 0.5056 | — | 0.4778 | 0.4862 (4/5) |
| qmlp Qwen3-8B MLP-512 head | 0.3981 | 0.4407 | 0.4426 | 0.4341 | 0.4222 | 0.4275 (5/5) |

- q14b OOMed in 8-bit at BS=4 and BS=2 (weights + unquantised embedding
  saturate the 80 % VRAM cap); whole arm switched to 4-bit nf4 double-quant
  BS=4 before any fold produced a result. Peak 15.9–16.8 GB.
- Missing folds never trained: q14b f2 (rouloul) and seed123 f3 (anchois) —
  GPU taken by another student, chain abandoned (exit 3), watcher log ends
  without a cutoff line; no result, no .done.
- No arm beats the v2 fullce level (~0.478) by a margin that matters;
  seed123 4-fold mean 0.4862 is the best partial. qmlp head is clearly worse.
- Gate v3 (Δk2 ≥ +0.005 cross-fitted, ≥4/5 folds, on proxy + exp.2 cell)
  cannot be run honestly until q14b f2 and seed123 f3 exist.

## Kaggle

Unchanged: latest submission v54 ref 59905519 COMPLETE public 0.682;
v52 ref 59888182 0.684; v51 0.693; best v8 0.696. Rank 4,172.
Kernel COMPLETE. No preflight candidate → no submission this night.

## Next night (2026-12-17 18:15)

1. Fresh scan; redeploy the 2 missing folds (q14b f2 4-bit, seed123 f3) on
   free machines with fresh signed manifests.
2. Gate v3 on complete OOFs (same criterion); submit directly only if the
   preflight passes.
3. If gate v3 fails, close the home-reader line with evidence and move to
   the next piste (V1-port vs v51 diagnostic still open).
