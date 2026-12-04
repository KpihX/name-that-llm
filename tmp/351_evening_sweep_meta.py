"""Atomic meta for the 2026-12-02 post-18:00Z NTL artifact sweep (§89).

Pure bookkeeping: no new (2699,18) fold-held OOF was found, so no signal was
force-fitted and no guarded_accept() call is applicable. Writes the meta via
*.json.tmp + os.replace so a crash cannot leave a half-written report.
"""
import json
import os
from datetime import UTC, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "outputs", "evening_sweep_meta.json")
GATE = os.path.join(ROOT, "assets", "outputs", "canonical_gate_evening_sweep_baseline.json")

with open(GATE) as fh:
    gate = json.load(fh)

meta = {
    "status": "COMPLETE",
    "title": "Evening sweep 2026-12-02 after 18:00Z — Kaggle datasets/kernels/models + HuggingFace",
    "run_at_utc": datetime.now(UTC).isoformat(),
    "window_check": {
        "is_open": True,
        "closes": "2026-12-03 07:45:00 Europe/Paris",
        "compute": "local orchestration only; OMP_NUM_THREADS=1 for CLI/JSON/light metric gate; no xssh dispatch, no GPU, no heavy download, no /tmp/ntl/ scratch claimed",
    },
    "mandate": "Find genuinely NEW fold-held OOF matrices or likelihood readouts with exact provenance (held-out ids / split hash); no label-inferred folds; no force-fit of feature-only, weight-only or partial-coverage artifacts.",
    "search_coverage": {
        "kaggle_datasets": [
            "kaggle datasets list -s ntl --sort-by updated --page-size 100",
            "kaggle datasets list -s name-that-llm --sort-by updated --page-size 100",
            "kaggle datasets list -s 'ntl oof' | 'ntl fold' | 'name that llm oof' | ntllm | 'ntl readout' --sort-by updated --page-size 30",
            "kaggle datasets list -s ntl | 'name that llm' --sort-by published --page-size 30",
            "kaggle datasets files <slug> --page-size 100 on every promising candidate",
            "kaggle datasets metadata <slug> -p /tmp/opencode/evening_sweep/<slug>",
        ],
        "kaggle_kernels": [
            "kaggle kernels list --competition name-that-llm --sort-by dateCreated --page-size 50",
            "kaggle kernels pull <slug> -p /tmp/opencode/evening_sweep/kernels/<short> -m on the two post-18Z kernels",
        ],
        "kaggle_models": [
            "kaggle models list -s ntl | 'name that llm' --sort-by createTime --page-size 25",
        ],
        "huggingface": [
            "GET https://huggingface.co/api/datasets?search=name-that-llm|name%20that%20llm|ntl|llm%20authorship&sort=lastModified&direction=-1&limit=30",
            "GET https://huggingface.co/api/models?search=name-that-llm|name%20that%20llm|ntl|ntllm&sort=lastModified&direction=-1&limit=30",
            "GET https://huggingface.co/api/models?author=HLDKNotFound&sort=lastModified&direction=-1&limit=100",
            "GET https://huggingface.co/api/models/HLDKNotFound/name-that-llm-expert1-deBERTa-v{2,3}?blobs=true",
            "GET https://huggingface.co/HLDKNotFound/name-that-llm-expert1-deBERTa-v{2,3}/resolve/main/{README.md,config.json,metrics.json,inference.py,deberta_stage2_meta.npz,deberta_val_meta.npz}",
        ],
    },
    "cutoff_utc": "2026-12-02T18:00:00Z",
    "new_candidates": [
        {
            "ref": "HLDKNotFound/name-that-llm-expert1-deBERTa-v3",
            "created_utc": "2026-12-02T20:10:54Z",
            "last_modified_utc": "2026-12-02T20:11:03Z",
            "verdict": "NOT GATEABLE — weight-only + foreign-row probs, no fold provenance",
            "files": {
                "README.md": 159,
                "config.json": 1712,
                "metrics.json": 929,
                "inference.py": 8850,
                "deberta_stage2_meta.npz": 7031581,
                "deberta_val_meta.npz": 2948671,
                "weights.pt": 1747373519,
                "tokenizer.json": 8340130,
                "tokenizer_config.json": 538,
            },
            "npz_arrays": {
                "deberta_stage2_meta.npz": {"probs": [13045, 18], "embeddings": [13045, 128], "targets": [13045]},
                "deberta_val_meta.npz": {"probs": [5481, 18], "embeddings": [5481, 128], "targets": [5481]},
            },
            "sha256_prefix": {
                "deberta_stage2_meta.npz": "df65f55011842db7516707c2",
                "deberta_val_meta.npz": "5d9b7358773006266de4cfe9",
            },
            "self_reported_val_ba": 0.5028192758679949,
            "local_argmax_acc": {"stage2": 0.496742, "val": 0.528371},
            "why_not_force_fitted": "No (2699,18) OOF: prob arrays cover 13045 stage-2 pool rows and 5481 val-holdout rows of the publisher's own dataset, with no train id vector, no held-out id list, no split hash / original_splits_sha256 and no fold manifest. labels are alphabetical config order, not canonical CLASSES order. weights.pt (1.74 GB) is a single full-fit DeBERTa-v3-large ArcFace head (5 MSD dropouts, subcenter_k=3), not fold adapters. Replaying it on official train would require assuming the publisher's split (label-inferred fold assignment) — the exact contamination route that rejected shadowes/ll8v5/gemma4/prvsiyan. Standalone BA ~0.50 is weak. No matrix written; F1/F2/F3 = N/A.",
        },
        {
            "ref": "HLDKNotFound/name-that-llm-expert1-deBERTa-v2",
            "created_utc": "2026-12-02T18:10:53Z",
            "last_modified_utc": "2026-12-02T18:11:02Z",
            "verdict": "NOT GATEABLE — same structure/provenance failure as v3",
            "files": {
                "README.md": 159,
                "config.json": 1703,
                "metrics.json": 925,
                "inference.py": 8838,
                "deberta_stage2_meta.npz": 7029882,
                "deberta_val_meta.npz": 2949584,
                "weights.pt": 1741068567,
                "tokenizer.json": 8340130,
                "tokenizer_config.json": 538,
            },
            "npz_arrays": {
                "deberta_stage2_meta.npz": {"probs": [13045, 18], "embeddings": [13045, 128], "targets": [13045]},
                "deberta_val_meta.npz": {"probs": [5481, 18], "embeddings": [5481, 128], "targets": [5481]},
            },
            "sha256_prefix": {
                "deberta_stage2_meta.npz": "482f9d26e1317200bf8bd0c5",
                "deberta_val_meta.npz": "4a6eb883bb94e2382c4c5a77",
            },
            "self_reported_val_ba": 0.47630158354332075,
            "local_argmax_acc": {"stage2": 0.465082, "val": 0.503193},
            "why_not_force_fitted": "Identical blocker to v3 (13045/5481 foreign rows, no id vector, no split hash, single full-fit weight file). No matrix written; F1/F2/F3 = N/A.",
        },
        {
            "ref": "verracodeguacas/glm53-segments-resolver",
            "last_updated_utc": "2026-12-02T19:37:55Z",
            "size_bytes": 27752,
            "files": {"LICENSE": 1268, "README.md": 10350, "glm_assets.py": 49810, "manifest.json": 12961, "mirrors.csv": 1159, "segments.csv": 4961},
            "verdict": "NOT GATEABLE — code + manifest only",
            "why_not_force_fitted": "Standard-library GLM-5.3/Flash GGUF segment resolver and mirror manifest (25 segment files, sha256/fp pins). The dataset's own description states 'No model weights here'. Zero predictions, zero OOF, zero train ids. Infrastructure repair for the withdrawn jamesliebel mirrors (cf. §§63/66), not a signal.",
        },
        {
            "ref": "hark99/name-that-llm-datasets",
            "last_updated_utc": "2026-12-02T19:39:02Z",
            "new_files": {"FRA-v0-3.csv": 211992066, "ming9999_maabench.parquet": 119932838},
            "pre_existing_small_file": "ming9999_gpt_terra.csv (4,099,905 B, already inventoried §46)",
            "verdict": "NOT GATEABLE — text pools, excluded by size + content",
            "why_not_force_fitted": "The dataset metadata has an empty description; the small companion file columns are index,id,text,source,domain,split,seed_id,role,model (no scores/probabilities/fold ids). The two files newly created at 19:39Z are 212 MB / 120 MB text-pool tables (maabench/FRA naming), above the small-file rule and with no evidence of a (2699,18) readout. No download, no imputation.",
        },
        {
            "ref": "jtheyogi/exp30-comp-desk-collision-w65",
            "last_run_utc": "2026-12-02T19:08:34Z",
            "cells": 38,
            "notebook_bytes": 332863,
            "verdict": "NOT GATEABLE — another fork of the already-audited 0.730 APEX pipeline",
            "why_not_force_fitted": "Only dataset/model sources are already-mined artifacts (dhruvtibarewal L24 + matched-clean + nlm-enc-v5, lightningv08, crtproduction, lumibee PB115, kirilltym, nuridudak, nishantdahal, prvsiyan, pjmathematician, zbigniewkirchner); Stage-3 is the jtheyogi sibling-collision/comp-desk rule already decoded in §69/§§75-82. No new portable OOF matrix/readout is referenced by any cell.",
        },
        {
            "ref": "verracodeguacas/glm53-segments-resolver-demo",
            "last_run_utc": "2026-12-02T19:38:14Z",
            "cells": 16,
            "notebook_bytes": 7369,
            "verdict": "NOT GATEABLE — resolver demo only",
            "why_not_force_fitted": "16-cell demo of glm_assets.find_segments/link_dir; no training, no predictions, no OOF.",
        },
    ],
    "older_hits_rechecked": [
        "HLDKNotFound/name-that-llm-dataset (HF 11:06:35Z — before cutoff; §46: text+labels only, 7 splits, no prediction column)",
        "sefacicek46/name-that-llm-18-model-forensic-xray-engine (16:55:51Z — before cutoff; §46: feature-only 2699x120)",
        "ramprasadatluri/name-that-llm-stylometry-features (07:55:27Z — before cutoff; §46: feature-only 2699x68)",
        "tarunnn123/ntl-gemma4-12b-reader-run5a (10:48:57Z — before cutoff; §49: provenance rejection)",
        "ystsuji/ntl-stage1-pool-union-meta (14:45:34Z — before cutoff; §46: text pool union)",
        "colajia/ntllm-vertex-gemini-aug / adisak/kimi-k3-reasoning-passages (before cutoff; text only)",
        "Kaggle models naotaka1128/ymgpalaqs mirrors (12-01/12-02 pre-cutoff; weight mirrors, §46)",
    ],
    "new_oof_matrices_written": 0,
    "guarded_accept_calls": 0,
    "guard_status": "NOT APPLICABLE — candidate count = 0. F1/F2/F3 are N/A, not 'pass'.",
    "canonical_gate_drift_check": {
        "meta": "assets/outputs/canonical_gate_evening_sweep_baseline.json",
        "baseline_nm": gate["baseline_nm"],
        "reference": gate["reference"],
        "distinct": gate["distinct"],
        "per_fold": gate["per_fold"],
        "drift": 0.0,
    },
    "gate_unchanged": {"ref": 0.7436545527933395, "lb_context": "history only: live Top-3 read 0.809-0.820 across 2026-12-01/02 snapshots (§§39/43/44); no fresh LB re-read this cycle; smoke fixture 0.776 is not a live observation"},
    "kaggle_action": {"push": False, "submit": False, "question_tool": False, "ledger_nbs_kernel_version": "untouched"},
}

tmp = OUT + ".tmp"
with open(tmp, "w") as fh:
    json.dump(meta, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
os.replace(tmp, OUT)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
