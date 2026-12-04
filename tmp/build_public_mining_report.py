"""Build assets/outputs/public_notebook_mining_meta.json from pulled public kernel metadata.

Research-only helper (no GPU, no compute). Reads tmp/pubnb_*/kernel-metadata.json
pulled with `kaggle kernels pull`, merges the hand-verified mechanism analysis below.
"""

from __future__ import annotations

import glob
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ANALYSIS = {
    "ozertuu/0-730-residual-sibling-gating-pb115-hybrid": {
        "shortname": "ozertuu_gate",
        "claimed_lb": "0.730+ (title); notebook body describes v99 as 0.731+ built on the verified 0.730 v41 backbone",
        "last_run_utc": "2026-12-01T10:55:35Z",
        "votes": 173,
        "mechanism": (
            "Clean re-packaging of the shared 0.730 stack: Stage-1 native Qwen3-Embedding-8B "
            "expert first (0.40 share), GSQ Qwen3.8-27B 3-bit reader at 0.0325, 5 L24 LoRA "
            "backbones + DeBERTa + Bayesian Gaussian heads + Sinkhorn-Knopp prior mix, plus a "
            "NEW 2-seed CPU stylometry LGBM (w=0.05, ~350 structural/punctuation/stopword "
            "features, claimed +0.0022..+0.0041 5-fold E2E OOF). Stage-2 PB-115 hybrid: 55% "
            "LR(C=0.025) + 45% 3-seed LGB18, hybrid-alpha 0.50->0.60, 40% coverage cap, "
            "user-conditioned GLM-5.3/Flash 160-token likelihood. Stage-3: All-GLM-Out guard, "
            "Sibling Odds 0.55 (margin 0.8), mass-preserving intra-family residual "
            "(pngy_residual.py), typographic invariants. GLM weights are the jamesliebel IQ3_XXS mirrors."
        ),
        "novelty_verdict": "Engineering/transparency refactor + small CPU stylometry add-on; no new portable OOF artifact.",
        "module_hashes": "all shared modules rewritten with docstrings (sha differs from the other four); functionally the same pipeline",
        "glm_segment_source": "jamesliebel/glm53-iq3xxs-segs-{a,b}-mirror + glm53-flash-iq3xxs-segs-mirror",
    },
    "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote": {
        "shortname": "lightningv08_glm54",
        "claimed_lb": "0.730 (V22 reference). Same kernel's V25=0.723 and V26=0.725 with both GPT+Gemini corrections active -> the extra correction HURT.",
        "last_run_utc": "2026-12-01T18:08:26Z",
        "votes": 155,
        "mechanism": (
            "Adds a decision rule to mathleteutd's scored 0.730 V8: when PB115 changes the "
            "preferred GLM sibling, the older 54-feature likelihood classifier arbitrates; "
            "GPT sibling correction only when the trained Qwen3.8-27B GSQ3 reader (3.25% share) "
            "prefers the alternative GPT model. Prompt-disjoint panels (1770 dev / 390 held-out "
            "prompts) claim +6/+3 net correct with 12/5 changed predictions. Qwen share peaks "
            "at 3.25-3.5%; 4% costs -0.005 at both alpha settings."
        ),
        "novelty_verdict": "Novel decision-rule idea (agreement-gated sibling correction), but LB evidence shows it regressed; core artifact still the shared stack.",
        "module_hashes": "modules identical to alexchilton/goodpjw except infer.py, comp_stack.py, prefix_variant_stage.py, family_update.py (new)",
        "glm_segment_source": "jinghengwu/ntl-glm53-iq3xxs-segs-{a,b} + ntl-flash-iq3xxs-segs",
    },
    "areebbb/0-729-the-model-lineup": {
        "shortname": "areebbb_lineup",
        "claimed_lb": "0.729 (notebook body explicitly: 'This notebook scores 0.729')",
        "last_run_utc": "2026-11-30T21:54:12Z",
        "votes": 151,
        "mechanism": (
            "'The Model Lineup' is the weighted reader ensemble itself: q14v5 3.0, n14b_clean "
            "2.5, q8v5 2.0, ll8v5 1.0, q25_14 1.0, deb 1.0; Sinkhorn 0.30 with target mix 0.35; "
            "centred twin weight 0.35->0.70; hybrid-alpha 0.45->0.50; native Q8 0.40; GSQ-27B "
            "switched OFF (gsq_share 0.0) so its time goes to native Q8 + GLM stage. Controlled "
            "paired LB runs: 30%->40% coverage alone = 0 (time-bound, not cap-bound); "
            "alpha 0.25->0.35 = +0.004; Qwen 3.5%->4% = -0.005. Run-to-run spread +/-0.001-0.002."
        ),
        "novelty_verdict": (
            "No new component: the 0.729 is a two-flag LB re-tune of lightningv08 V52. "
            "Most important finding for us: four changes with prompt-grouped OOF gains "
            "+0.0031..+0.0094 (intervals excluding 0) ALL LOST on the LB, in inverted order. "
            "This independently corroborates our project's 'OOF gain does not transfer' verdict."
        ),
        "module_hashes": "one 318,649-char code cell packaging the 37 original V52 cells verbatim",
        "glm_segment_source": "jinghengwu/ntl-glm53-iq3xxs-segs-{a,b} + ntl-flash-iq3xxs-segs",
    },
    "goodpjw2008/name-that-llm-paired-lb-ablations-lb-0-730": {
        "shortname": "goodpjw_ablate",
        "claimed_lb": "0.730 in title; markdown heading says LB 0.727 (self-reported inconsistency)",
        "last_run_utc": "2026-11-29T22:38:27Z",
        "votes": 63,
        "mechanism": "Paired LB ablations / diagnostic visualisations on mathleteutd's GLM Queue Ramp pipeline. No pipeline change.",
        "novelty_verdict": "Code-identical to alexchilton's notebook on every shared module (same sha256); value is the ablation log, not a new component.",
        "module_hashes": "all %%writefile modules byte-identical to alexchilton/name-that-llm-0-730-what-moved-the-board",
        "glm_segment_source": "jinghengwu/ntl-glm53-iq3xxs-segs-{a,b} + ntl-flash-iq3xxs-segs",
    },
    "alexchilton/name-that-llm-0-730-what-moved-the-board": {
        "shortname": "alexchilton_moved",
        "claimed_lb": "0.730 (private copy of mathleteutd's 0.730 notebook, submission 58979099)",
        "last_run_utc": "2026-11-27T14:00:59Z",
        "votes": 44,
        "mechanism": "Full historical submission ledger (137 scored submissions) around the unchanged mathleteutd V8 pipeline; no new model.",
        "novelty_verdict": "Provenance/audit notebook only. Its own notes: 44 of 48 climb steps came from running a public notebook unchanged.",
        "module_hashes": "all %%writefile modules byte-identical to goodpjw2008's notebook",
        "glm_segment_source": "jinghengwu/ntl-glm53-iq3xxs-segs-{a,b} + ntl-flash-iq3xxs-segs",
    },
}

# Verified file sizes from `kaggle datasets files <slug>` (bytes).
DATASET_SIZES_MB = {
    "lumibee/ntl-prefixb-full-115": 2.75,
    "kirilltym/ntl-spectral-style-heads-paired-4404": 34.4,
    "josephadamski91/ntl-atlas-qwen3-8b-v1": 441.2,
    "dhruvtibarewal/nlm-enc-v5": 793.4,
    "lightningv08/ntl-olmo2-native24-final-inference-assets": ">2000 (paginated)",
    "dhruvtibarewal/nlm-l24-adapters-v5": ">1300 (paginated)",
    "dhruvtibarewal/nlm-l24-adapters": 632.0,
    "nuridudak/ntl-q14-lora-v4": 180.1,
    "nuridudak/ntl-two-stage-encoders": 1813.0,
    "nishantdahal/ntl-two-stage-lora": 317.7,
    "pjmathematician/ultrabert-380m-ntl": 2276.1,
    "bbucxi/qwen35-9b-safetensors": 19329.3,
    "jinghengwu/ntl-glm53-iq3xxs-segs-a": 145071.8,
    "crtproduction/name-that-llm-open-pool": 138.3,
    "dhruvtibarewal/nlm-matched-clean": 83.4,
    "nuridudak/ntl-svc-prefit-pool-v4n": 134.8,
    "zbigniewkirchner/ntl-qwen3-8b-lora-claude-head": 321.1,
    "seyitkaangunes/ntl-extra-api-passages": 4.7,
    "dophuchung/ntl-proxy-generations": 0.9,
    "lucasboesen/ntl-free-proxy-generations": 7.7,
    "dhruvtibarewal/nlm-offline-wheels": 45.2,
}

ALREADY_LOCAL = {
    "crtproduction/name-that-llm-open-pool": "assets/inputs/open_pool/",
    "dhruvtibarewal/nlm-matched-clean": "assets/inputs/matched_clean/",
    "nuridudak/ntl-svc-prefit-pool-v4n": "assets/inputs/svc_prefit/ + assets/inputs/pool_v4n/",
    "zbigniewkirchner/ntl-qwen3-8b-lora-claude-head": "assets/inputs/lora_heads/",
    "kirilltym/ntl-spectral-style-heads-paired-4404": "assets/inputs/new_oof3/night24_readout_banks/ (COMPLETE.json: full_fit=true, fold_adapter=false -> no OOF, leakage risk)",
    "abdullah1afify/ntl-generations": "assets/inputs/abdullah/",
    "prvsiyan/prvsiyans-extended-name-that-llm-dataset": "assets/inputs/prvsiyan/",
    "nishantdahal/ntl-two-stage-lora": "assets/inputs/utkarsh/ (equivalent readout/OOF family)",
    "seyitkaangunes/ntl-extra-api-passages": "assets/inputs/external/",
    "dophuchung/ntl-proxy-generations": "assets/inputs/external/",
    "lucasboesen/ntl-free-proxy-generations": "assets/inputs/external/",
}


def assess(slug: str) -> dict:
    mb = DATASET_SIZES_MB.get(slug)
    return {
        "slug": slug,
        "size_MB_from_kaggle_datasets_files": mb,
        "small_enough_to_download_le_500MB": (mb <= 500)
        if isinstance(mb, (int, float))
        else "unknown/paginated",
        "already_in_local_inventory": ALREADY_LOCAL.get(slug, False),
        "contains_train_OOF_probabilities": slug
        in {
            "kirilltym/ntl-spectral-style-heads-paired-4404",  # readouts, but full_fit -> unusable OOF
        },
        "kaggle_only": slug
        in {
            "jinghengwu/ntl-glm53-iq3xxs-segs-a",
            "jinghengwu/ntl-glm53-iq3xxs-segs-b",
            "jinghengwu/ntl-flash-iq3xxs-segs",
            "jamesliebel/glm53-iq3xxs-segs-a-mirror",
            "jamesliebel/glm53-iq3xxs-segs-b-mirror",
            "jamesliebel/glm53-flash-iq3xxs-segs-mirror",
            "lumibee/ntl-prefixb-full-115",
            "lightningv08/ntl-olmo2-native24-final-inference-assets",
            "dhruvtibarewal/nlm-l24-adapters-v5",
        },
    }


def main() -> None:
    notebooks = []
    for meta_path in sorted(ROOT.glob("tmp/pubnb_*/kernel-metadata.json")):
        meta = json.loads(meta_path.read_text())
        slug = meta["id"]
        a = ANALYSIS[slug]
        ipynb = meta_path.parent / meta["code_file"]
        nb = json.loads(ipynb.read_text())
        cells = nb["cells"]
        deps = {
            "dataset_sources": [d for d in meta["dataset_sources"] if d],
            "kernel_sources": meta["kernel_sources"],
            "model_sources": meta["model_sources"],
        }
        key_deps = [
            "lumibee/ntl-prefixb-full-115",
            "kirilltym/ntl-spectral-style-heads-paired-4404",
            "nishantdahal/ntl-two-stage-lora",
            "josephadamski91/ntl-atlas-qwen3-8b-v1",
            "nuridudak/ntl-q14-lora-v4",
            "jinghengwu/ntl-glm53-iq3xxs-segs-a",
            "jamesliebel/glm53-iq3xxs-segs-a-mirror",
            "alexchilton/llama-3-1-8b-base/Transformers/default/1",
            "qwen-lm/qwen-3/Transformers/8b-base/1",
        ]
        notebooks.append(
            {
                "slug": slug,
                "title": meta["title"],
                "author_from_kaggle_list": {
                    "ozertuu/0-730-residual-sibling-gating-pb115-hybrid": "Ertugrul Ozer",
                    "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote": "Vladislav Lavrentev",
                    "areebbb/0-729-the-model-lineup": "Areeb Ali",
                    "goodpjw2008/name-that-llm-paired-lb-ablations-lb-0-730": "goodpjw2008",
                    "alexchilton/name-that-llm-0-730-what-moved-the-board": "alex chilton",
                }[slug],
                "kaggle_url": f"https://www.kaggle.com/code/{slug}",
                "claimed_lb": a["claimed_lb"],
                "last_run_utc": a["last_run_utc"],
                "votes_at_audit": a["votes"],
                "pull_dir": str(meta_path.parent.relative_to(ROOT)),
                "notebook_bytes": ipynb.stat().st_size,
                "cells": {
                    "total": len(cells),
                    "markdown": sum(c["cell_type"] == "markdown" for c in cells),
                    "code": sum(c["cell_type"] == "code" for c in cells),
                },
                "gpu": meta["enable_gpu"],
                "internet": meta["enable_internet"],
                "machine": meta["machine_shape"],
                "is_private": meta["is_private"],
                "novel_mechanism": a["mechanism"],
                "novelty_verdict": a["novelty_verdict"],
                "module_identity_note": a["module_hashes"],
                "glm_segment_source": a["glm_segment_source"],
                "dependencies": deps,
                "key_dependency_assessment": [
                    assess(d)
                    for d in key_deps
                    if d in deps["dataset_sources"] or d in deps["model_sources"]
                ],
            }
        )

    report = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "task": "Mine public >=0.73 Name That LLM notebooks for portable components missing from our stack",
        "compute_placement": "document/CLI research only; no GPU work, no submission, no kernel push",
        "extraction_commands": [
            "cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm",
            "kaggle kernels list -s 'name that llm' --page-size 50",
            "kaggle kernels list -s 'name that llm' --page-size 50 --page 2",
            'exa search -n 8 -s 4 "Kaggle Name That LLM 0.730 residual sibling gating PB115 hybrid Ertugrul Ozer"',
            "kaggle kernels pull <slug> -p tmp/pubnb_<shortname>/ -m   (5 slugs, see notebooks[].pull_dir)",
            "kaggle datasets files <slug>   (size checks for 20+ candidate dependencies)",
            "kaggle datasets download -d lumibee/ntl-prefixb-full-115 -p assets/inputs/new_oof5/lumibee_prefixb115 --unzip",
        ],
        "slugs_found": {
            "target_a": "ozertuu/0-730-residual-sibling-gating-pb115-hybrid",
            "target_b": "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote",
            "target_c": "areebbb/0-729-the-model-lineup",
            "other_ge_0_73": [
                "goodpjw2008/name-that-llm-paired-lb-ablations-lb-0-730",
                "alexchilton/name-that-llm-0-730-what-moved-the-board",
            ],
        },
        "notebooks": notebooks,
        "shared_dependency_core": {
            "n_datasets_shared_by_all_five": 24,
            "n_distinct_nonempty_datasets_union": 30,
            "note": "All five notebooks attach the identical 24-dataset core, the same 10 kernel sources and the same 9 Kaggle model sources. The only 6 differing datasets are the GLM IQ3_XXS segments (jamesliebel mirrors for ozertuu, jinghengwu originals for areebbb/lightningv08, none attached by alexchilton/goodpjw). They are forks of ONE pipeline, not independent solutions.",
            "kernel_sources": sorted(
                {k for n in notebooks for k in n["dependencies"]["kernel_sources"]}
            ),
            "model_sources": sorted(
                {m for n in notebooks for m in n["dependencies"]["model_sources"]}
            ),
        },
        "small_dataset_download": {
            "downloaded": {
                "slug": "lumibee/ntl-prefixb-full-115",
                "license": "CC0-1.0",
                "total_bytes": 2752510,
                "path": "assets/inputs/new_oof5/lumibee_prefixb115/",
                "files": [
                    "flash_features.csv",
                    "glm53_features.csv",
                    "paired_token_features.parquet",
                    "spec.json",
                ],
                "shape": "2699 rows (all official train ids) x 25 + 25 + 61 features = 115 columns",
                "has_labels": False,
                "has_oof_probabilities": False,
                "what_it_enables": (
                    "Faithful train-side PB115 readout: spec.json defines features_54 (54) + features_61 "
                    "(61 token-aligned paired GLM/Flash differences). The public stage fits 55% LR(C=0.025) "
                    "+ 45% 3-seed LGB18 on these train features and the train labels, then applies to GLM "
                    "likelihood features computed on test via Kaggle GGUF segments. With this file we can "
                    "refit the SAME head under prompt-grouped folds on train only and guard-check the "
                    "resulting OOF signal (no GPU needed for the train-side part)."
                ),
                "caveat": "Features were computed on train text with GLM-5.3/Flash; a head fitted on all 2699 rows and scored on the same rows is in-sample. Prompt-grouped OOF is mandatory, plus the standard outer0 F1<0.75 / corr<0.88 / gain>+0.005 guards.",
            },
            "attempted_but_skipped": {
                "slug": "kirilltym/ntl-spectral-style-heads-paired-4404",
                "reason": "download hit storage.googleapis.com SSL verify error; REDUNDANT anyway - already present at assets/inputs/new_oof3/night24_readout_banks/ and COMPLETE.json says full_fit=true / fold_adapter=false (no OOF, leakage risk, previously rejected).",
            },
            "preexisting_in_new_oof5_not_mine": [
                "README.md and oof_dump_{ll8v5,q14v5,q8v5}.npz + ntl-honest-oof-l24-readers.zip (dated 2026-11-29): honest OOF log-probs (5,2699,18) of the three L24 readers, from kaushikkaushik/ntl-honest-oof-and-prompt-grouped-cv.",
                "olmo2_native24/ (created concurrently during this audit by another worker).",
            ],
        },
        "bottom_line": {
            "portable_new_oof_signal_found": False,
            "why": (
                "The 0.730-0.729 public notebooks do NOT contain a new downloadable OOF matrix or readout "
                "that we lack. Their edge comes from (a) a shared dual-T4 Kaggle-only pipeline with "
                "25 GLM-5.3/Flash IQ3_XXS GGUF segments (~145 GB for part A alone), (b) Kaggle-hosted "
                "model attachments and fold adapters, and (c) LB-tuned blend weights (alpha 0.45-0.60, "
                "native 0.40, Qwen GSQ 3.25-3.5%). The novel decision rules (Sibling Odds, guarded "
                "returns, GPT agreement gate, mass-preserving residual) are pure Python and already "
                "described in our docs/STATE.md as attempted/tuned-out; one of them (the GPT agreement "
                "gate) measurably LOST on the LB (0.730 -> 0.723/0.725)."
            ),
            "most_addable_item": "lumibee/ntl-prefixb-full-115 (2.8 MB, downloaded) enables a clean prompt-grouped OOF test of the PB-115 hybrid head on our own canonical k=2 gate - worth a future campus run, not a submission.",
            "guard_reminder": "Any derived signal must pass outer0 F1<0.75, corr<0.88, cross-fitted gain>+0.005 and reproducibility on a second fold before it can move the baseline.",
        },
        "board_context": (
            "Live Kaggle Top-3 from assets/outputs/lb_target.json (captured 2026-12-01T21:49:13Z): "
            "0.820 / 0.809 / 0.809. External track (Research Terminal, board 2026-11-30 18:00 ET): "
            "leader 0.820, top-10 line 0.728, best scored by that tracker 0.726. The public 0.730 "
            "notebooks sit near top-10%, far below the live Top-3; our best real LB remains 0.696 (v8)."
        ),
        "source_urls": [
            "https://www.kaggle.com/code/ozertuu/0-730-residual-sibling-gating-pb115-hybrid",
            "https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote",
            "https://www.kaggle.com/code/areebbb/0-729-the-model-lineup",
            "https://www.kaggle.com/code/goodpjw2008/name-that-llm-paired-lb-ablations-lb-0-730",
            "https://www.kaggle.com/code/alexchilton/name-that-llm-0-730-what-moved-the-board",
            "https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115",
            "https://autoresearch-arena.github.io/contests/name-that-llm/",
        ],
    }
    out = ROOT / "assets/outputs/public_notebook_mining_meta.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(notebooks)} notebooks)")


if __name__ == "__main__":
    main()
