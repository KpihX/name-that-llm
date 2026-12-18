# Night 2026-12-17/18 — reader v3 OOF complete, gate v3 FAIL (primary)

## Missing folds completed (2026-12-17 evening)
- seed123 f3 (raie, RTX 3090): exit 0 19:07:38 CET, held_acc ep3 0.4805.
  seed123 mean ep3 (5/5) = 0.4850.
- q14b f2 (nandou, A5000, 4-bit nf4 BS=4): exit 0 19:44:21 CET, held_acc ep3 0.5019.
  q14b mean ep3 (5/5) = 0.4791.
- Other arms (5/5, from 2026-12-16): llama 0.4750, qmlp 0.4275.
- OOF reader v3 therefore complete 5/5 for all four arms.

## Watcher incident
- VM watcher `watch_gate_v3.sh` died again after the 20:00 check-in: log stops
  20:05:10 CET during the scp of `reader-v3-out/` (175 MB, mostly
  `*_features.npy`) to atlas; only a partial 2.4 MB `nandou/` arrived, gate
  never launched that evening.
- Fix at Friday 07:30 close: gate only needs `*_meta.json` + `*_logits.npy`
  (3.3 MB total). Minimal tarball (2.9 MB, sha256 verified on atlas,
  `gate_reader_v3.py` sha256 7ed8ede8...) deployed to atlas
  `/tmp/ntl/gate16/`, py_compile OK, gate run CPU 07:27:12-07:27:13 CET,
  exit 0. Results retrieved to `gate17-out/` (workspace) and
  `tmp/reader_v3/gate_reader_v3_results.json` (repo).

## Gate v3 verdict — PRIMARY FAIL
Pre-declared primary: `ens3v3_last` (q14b+llama+seed123, ep3), criterion
cross-fit delta k2 >= +0.005 and >= 4/5 folds positive, vs deployable proxy
(k2 0.6830, grouped BA 0.6794).

- ens3v3_last: BA 0.5145, k2 alone 0.5167, cross-fit delta **+0.0026**,
  chosen w [0.05,0.05,0.05,0.08,0.05], 4/5 folds positive -> **FAIL**
  (delta 0.00258 < 0.005).
- ens3v3_last2: delta -0.0003, 3/5 -> FAIL. ens4v3_last: +0.0015, 3/5 -> FAIL.
- Single arms last: q14b +0.0013 (2/5), llama +0.0013 (4/5),
  seed123 +0.0010 (3/5) -> FAIL.
- Exploratory only (not the primary, no cherry-picking): qmlp_last
  +0.0057, 4/5, w=0.08 all folds; q14b_last2 +0.0043, 5/5.
- Reader on exp2 cell cross-fit: delta vs exp2 cell -0.0013 (reader adds
  nothing once FAM/GLM are at exp2 weights). Joint FAM/GLM/reader cross-fit
  selects reader w 0.05 on 2/5 folds, 0 on 3/5.
- Reference reader14b (previous): BA 0.5872, proxy+0.10 delta +0.0295 —
  the home-trained reader v3 ensemble (BA 0.5145) is far below that signal.

Conclusion: home reader piste (v2 gate FAIL 2026-12-16, v3 primary FAIL
2026-12-18) is closed as an additive signal at this recipe/scale. No
preflight candidate, no Kaggle submission.

## Kaggle (checked 2026-12-18 ~07:28 CET, direct API)
- Latest submission ref 59905519 (v54) COMPLETE, public 0.682; v52 0.684,
  v51 0.693, best v8 0.696. Kernel COMPLETE. Rank 4309.

## Clean close (Friday 2026-12-18, window ends 07:45 CET)
- atlas: GPU 0 %, 147 MiB, no train/gate/watch process.
- nandou: GPU 0 %, 357 MiB, no process of ours.
- raie: GPU 100 %, 22073 MiB, no process of ours (another user; untouched).
- Next: weekend window Fri 18:10 -> Mon 07:45 CET; V1-port vs v51
  diagnostic remains the open piste, reader home piste closed.
