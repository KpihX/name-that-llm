#!/usr/bin/env python3
"""Night phase 2 — F1 (contamination) check on clean-provenance public-head OOFs.

F1 (repo guard): a base signal fails iff its argmax accuracy on a prompt-disjoint
held-out outer fold is >= 0.75 (the cTS precedent: outer0 0.8386 -> fail).

Signals checked here (all (2699,18), CLASSES order, train.csv row order):
  - lora_fivefold_center_oof.npy : fold ids = fivefold outer0..4 `ids` in
    resources/lora-heads/lora24-fivefold/outer{k}/validation_features.npz
    (unicode <U12 arrays -> loaded with allow_pickle=False).
  - lora_s7_center_oof.npy : fold ids = s7 job_0..4 `ids` in
    resources/lora-heads/lora24-s7/job_{k}/valid_features.npz. Those are
    object-dtype arrays whose payload is a pickle stream; the payload is
    NEVER unpickled. Instead the ids are recovered by pure opcode parsing
    (pickletools.genops): the stream contains only numpy._core.multiarray
    _reconstruct / numpy.ndarray / numpy.dtype globals plus 540 plain
    12-char hex id strings, verified by disassembly before extraction.
  - lora_dariush_oof.npy : fold ids = dariush-oof/fold_runB_*.npy (2699,) int8.
  - lora_utkarsh_oof.npy : fold ids = utkarsh-two-stage/folds.npy (2699,) int64.

Reports per-fold argmax accuracy AND balanced accuracy, plus overall.
Own implementation; no repo script imported or executed; read-only on the
downloaded datasets; no Kaggle call.
"""
import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "assets" / "outputs"
# NOTE (repo copy): LH is the 756 MB public-heads download dir
# (workspace resources/lora-heads/ — see docs/NIGHT_2026-12-10_LORA_HEADS.md).
# In the Muse workspace it is Path.home()/"workspace"/"hackathon-llm"/"resources"/"lora-heads".
LH = ROOT / "resources" / "lora-heads"
TRAIN = ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv"

CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
F1_THRESHOLD = 0.75


def load_oof(name):
    a = np.load(CODE / name, allow_pickle=False).astype(float)
    assert a.shape == (2699, 18), f"{name}: {a.shape}"
    assert np.isfinite(a).all(), f"{name}: non-finite"
    return a


def s7_ids_from_npz(path):
    """Recover the id strings from an object-dtype ids.npy inside an npz
    WITHOUT unpickling: parse the pickle opcodes and collect the string
    constants. The stream is verified to contain only numpy reconstruction
    globals + plain id strings (see disassembly in the run log)."""
    with zipfile.ZipFile(path) as z:
        data = z.read("ids.npy")
    hlen = int.from_bytes(data[8:10], "little")
    header = data[10:10 + hlen]
    assert b"'|O'" in header, f"unexpected ids dtype header: {header!r}"
    payload = data[10 + hlen:]
    ops = list(pickletools.genops(payload))
    # Safety: the only globals the stream may reference are numpy's.
    globals_seen = []
    str_args = []
    for op, arg, _pos in ops:
        if op.name in ("GLOBAL", "STACK_GLOBAL"):
            globals_seen.append(op.name)
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE") and isinstance(arg, str):
            str_args.append(arg)
    # The string constants are, in order: numpy._core.multiarray, _reconstruct,
    # numpy, ndarray, dtype, O8, |, then the 540 train ids.
    assert str_args[:7] == ["numpy._core.multiarray", "_reconstruct", "numpy",
                            "ndarray", "dtype", "O8", "|"], f"unexpected prefix: {str_args[:7]}"
    ids = str_args[7:]
    assert len(ids) == 540 or len(ids) == 539, f"unexpected id count {len(ids)}"
    assert all(len(s) == 12 and all(c in "0123456789abcdef" for c in s) for s in ids), \
        "non-hex id strings in payload"
    return np.array(ids)


def fold_report(name, oof, fold_of_row, y, fold_labels):
    pred = oof.argmax(1)
    rows = {}
    for f in fold_labels:
        m = fold_of_row == f
        acc = float(accuracy_score(y[m], pred[m]))
        ba = float(balanced_accuracy_score(y[m], pred[m]))
        rows[int(f)] = {"n": int(m.sum()), "acc": acc, "ba": ba}
    overall = {"n": int(len(y)),
               "acc": float(accuracy_score(y, pred)),
               "ba": float(balanced_accuracy_score(y, pred))}
    passed = all(r["acc"] < F1_THRESHOLD for r in rows.values()) and overall["acc"] < F1_THRESHOLD
    return {"signal": name, "per_fold": rows, "overall": overall,
            "f1_pass": bool(passed), "threshold": F1_THRESHOLD}


def main():
    train = pd.read_csv(TRAIN)
    y = np.array([CLASSES.index(m) for m in train["model"]])
    id_to_row = {tid: i for i, tid in enumerate(train["id"])}
    assert len(train) == 2699

    results = {}

    # ---- fivefold center: outer ids from validation_features.npz (unicode) ----
    fold_of_row = np.full(2699, -1, dtype=int)
    for k in range(5):
        z = np.load(LH / f"lora24-fivefold/outer{k}/validation_features.npz",
                    allow_pickle=False)
        ids = [str(s) for s in z["ids"]]
        rows = [id_to_row[i] for i in ids]
        assert all(fold_of_row[r] == -1 for r in rows), f"outer{k} overlaps another outer"
        fold_of_row[rows] = k
    assert (fold_of_row >= 0).all(), "fivefold outers do not cover all 2699 rows"
    print("fivefold outers: sizes", [int((fold_of_row == k).sum()) for k in range(5)],
          "disjoint, coverage 2699/2699", flush=True)
    oof = load_oof("lora_fivefold_center_oof.npy")
    results["lora_fivefold_center"] = fold_report("lora_fivefold_center", oof,
                                                  fold_of_row, y, range(5))

    # ---- s7 center: job ids parsed from the pickle payload (no unpickling) ----
    fold_of_row_s7 = np.full(2699, -1, dtype=int)
    for k in range(5):
        ids = s7_ids_from_npz(LH / f"lora24-s7/job_{k}/valid_features.npz")
        rows = [id_to_row[i] for i in ids]
        assert all(fold_of_row_s7[r] == -1 for r in rows), f"job_{k} overlaps another job"
        fold_of_row_s7[rows] = k
    assert (fold_of_row_s7 >= 0).all(), "s7 jobs do not cover all 2699 rows"
    print("s7 jobs: sizes", [int((fold_of_row_s7 == k).sum()) for k in range(5)],
          "disjoint, coverage 2699/2699", flush=True)
    oof = load_oof("lora_s7_center_oof.npy")
    results["lora_s7_center"] = fold_report("lora_s7_center", oof,
                                            fold_of_row_s7, y, range(5))

    # ---- cross-check: dariush fold array vs s7 jobs (same run, per report) ----
    dariush_fold = np.load(LH / "dariush-oof/fold_runB_lucasboesen_lora24_s7.npy",
                           allow_pickle=False)
    assert dariush_fold.shape == (2699,)
    oof_plain = load_oof("lora_s7_plain_oof.npy")
    # per-dariush-fold BA of s7 plain should reproduce the report's per-job BAs
    # (0.4759/0.4613/0.4667/0.5000/0.4981) as a set, up to fold relabelling.
    pred_plain = oof_plain.argmax(1)
    dariush_fold_bas = sorted(round(float(balanced_accuracy_score(
        y[dariush_fold == f], pred_plain[dariush_fold == f])), 4) for f in range(5))
    print("s7 plain BA by dariush-fold (sorted):", dariush_fold_bas,
          " (report per-job: [0.4613, 0.4667, 0.4759, 0.4981, 0.5000])", flush=True)
    oof = load_oof("lora_dariush_oof.npy")
    results["lora_dariush"] = fold_report("lora_dariush", oof, dariush_fold, y, range(5))

    # ---- utkarsh: folds.npy ----
    utk_fold = np.load(LH / "utkarsh-two-stage/folds.npy", allow_pickle=False)
    assert utk_fold.shape == (2699,)
    print("utkarsh folds bincount:", np.bincount(utk_fold).tolist(), flush=True)
    oof = load_oof("lora_utkarsh_oof.npy")
    results["lora_utkarsh"] = fold_report("lora_utkarsh", oof, utk_fold, y, range(5))

    for key, r in results.items():
        print(f"\n== {r['signal']} ==", flush=True)
        for f, d in r["per_fold"].items():
            print(f"  fold {f}: n={d['n']} acc={d['acc']:.4f} BA={d['ba']:.4f} "
                  f"{'FAIL >=0.75' if d['acc'] >= 0.75 else 'ok'}", flush=True)
        print(f"  overall: n={r['overall']['n']} acc={r['overall']['acc']:.4f} "
              f"BA={r['overall']['ba']:.4f}", flush=True)
        print(f"  F1: {'PASS' if r['f1_pass'] else 'FAIL'} "
              f"(threshold acc < {r['threshold']})", flush=True)

    with open(CODE / "night_phase2_f1.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nWrote", CODE / "night_phase2_f1.json", flush=True)
    return results


if __name__ == "__main__":
    main()
