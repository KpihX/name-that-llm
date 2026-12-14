# Weekend 2026-12-12/13 — APEX v8 reproduction on Polytechnique X machines

Session window: Fri 2026-12-12 18:10 → Mon 2026-12-14 07:45 CET. Closed Mon 07:30
check: no Muse job left on `lieu` or `gennaria`, GPU 0% / ~140 MiB on both.
Detail journal: `PROGRESS.md` in the Muse workspace (outside this repo).
Runner scripts and run logs: `tmp/weekend-2026-12-12-13/`.

## Result

**The full v8 pipeline is reproduced end to end on X hardware (run4, `lieu`,
RTX 3090 24 GB, Sun 14:04→17:11, 3 h 07).** No SKIPPED stage except the
zero-weight tfidf member: comp_stack DONE (3 118 s, exit 0), GSQ 27B scored
2 699 rows (blend agreement 0.788), native folds 0–4, infer exit 0, V1 applied
(809 blended, changed 2.63%). Train-as-test BA 0.9618 — inflated by
construction, **not** comparable to CV 0.751648 / LB 0.696. The LB score itself
can only be re-verified by a Kaggle submission.

## Runs

| run | host / GPU | outcome |
|---|---|---|
| phase B try 1 (Sat 18:34) | lieu 3090 | died: `get_ipython` NameError (14 `%%writefile` cells under plain python). Fix: launch via venv `ipython`. |
| phase B try 2 (Sat 21:35→22:53) | lieu 3090 | infer exit 0, submission written pre-V1 (train-as-test BA 0.9744 inflated); died on V1 smoke: `GLIBCXX_3.4.32 / GLIBC_2.38 not found` (AlmaLinux 9). COMP/GSQ/QWEN-GROUPS skipped. |
| phase B try 3 (Sun 07:43→09:51) | lieu 3090 | V1 applied (glibc 2.39 userland wrapper), BA 0.9592 inflated; COMP skipped (Qwen2.5-7B + Qwen3-4B-base missing from manifest), GSQ skipped (mono-GPU stride `::2` bug). |
| run4 (Sun 14:04→17:11) | lieu 3090 | **complete, no SKIPPED**, BA 0.9618 inflated. Extra models fetched fresh (2 ok / 0 fail), GSQ stride patched `::2`→`::1`. |
| run5 (Sun 18:31→22:18) | gennaria RTX 2000 Ada 16 GB | partial: infer exit 0, GSQ 2 699 rows (agreement 0.787), native folds OK, submission written; comp_stack failed (2777 s, `JSONDecodeError` on `lora20_q25_instyle` tokenizer in the gennaria copy → COMP SKIPPED); V1 failed (`AssertionError`: no `ntl-segrun` with expected sha256 + `lib/` in the gennaria copy). |

Phase A staging: `lieu` complete (~590 Go, per-file pass 1 184/1 184, 0 fail);
`gennaria` backup copy completed Sun 08:24 after a fresh-URL retry
(67 ok / 0 fail, 589 Go) — but run5 shows two corrupt/mismatched items in that
copy (lora tokenizer JSON, ntl-segrun), so it is not a byte-faithful reserve.

## Fixes landed in the runners (`tmp/weekend-2026-12-12-13/`)

- Launch notebook via venv `ipython` (not plain python), `pyarrow` in venv,
  `test.csv` = train (2 699 rows) guard, GSQ 1 worker + stride patch.
- V1 via extracted glibc 2.39 / libstdc++ 14.2 userland (`ld-linux
  --library-path` wrapper), downloaded/extracted by the runner if absent.
- `find_checkpoint` requires real shards (index + shards present) and excludes
  embedding paths; `USE_HUB_KERNELS=NO`.
- Fetch validation: extracted archive size vs manifest (uncompressed-size
  manifest bug was the root cause of the 10–11 Dec failures).

## Kaggle / preflight

- No submission this weekend. Preflight evaluated Sun 18:15 on the patched
  notebook: blocked, `no CV gain: 0.751648 <= baseline` (exit 3). Duplicate v8
  submission is also barred by the ledger. A submission needs either a
  calibration/repro decision or a candidate with a real grouped-CV gain.
- Rank drifted without submitting: 3 452 (Sat 20:00) → 3 646 (Mon 07:52).
  Last submission unchanged: 2026-12-04, 0.693, ref 59365124. Best 0.696.

## Next

1. Decide: calibration candidate with real CV gain vs repro submission.
2. If the gennaria 16 GB fallback is still wanted, repair its copy first
   (lora tokenizer JSON + ntl-segrun sha/lib) — or drop it; run4 already
   validated the full pipeline on 24 GB.
3. `lieu` /Data is 100% full (1.9 Go free Mon 07:47); staging there needs
   cleanup or /tmp.
