"""
Offline verification tests for Track B (ml/train_diff_model.py, ml/scorer.py,
ml/diff_detector.joblib, ml/diff_detector_portable.json.gz, and ml/diff_model_metadata.json).
Runs completely locally with no Hugging Face download.

Run from the repo root:
    python3 ml/test_diff_model.py
"""

import json
import os
import sys

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import extract_added_removed_text, extract_diff_features
from scorer import (
    DEFAULT_DIFF_JOBLIB_PATH,
    DEFAULT_DIFF_METADATA_PATH,
    DEFAULT_DIFF_PORTABLE_PATH,
    DIFF_FEATURE_COLS,
    load_diff_detector,
)
from train_diff_model import clean_wetbench_text


def score_with_joblib_bundle(bundle, before_text, after_text, clean_input=True):
    """Score a (before, after) pair using the saved scikit-learn Track B bundle."""
    feats = extract_diff_features(before_text, after_text, clean_input=clean_input, min_words_per_line=1)
    added_str, _ = extract_added_removed_text(feats["before_clean"], feats["after_clean"])
    num_vec = np.array([[float(feats[col]) for col in bundle["feature_cols"]]], dtype=float)
    X_s = bundle["scaler"].transform(num_vec)
    X_t = bundle["vectorizer"].transform([added_str])
    X_comb = hstack([csr_matrix(X_s), X_t])
    return float(bundle["classifier"].predict_proba(X_comb)[0][1])


def main():
    passed = 0
    failed = 0

    # ------------------------------------------------------------
    # TEST 1: Saved joblib bundle, portable diff model, and metadata exist & load cleanly
    # ------------------------------------------------------------
    print("=== Test 1: Load saved Track B diff model artifacts and metadata ===")

    if not (
        os.path.exists(DEFAULT_DIFF_JOBLIB_PATH)
        and os.path.exists(DEFAULT_DIFF_PORTABLE_PATH)
        and os.path.exists(DEFAULT_DIFF_METADATA_PATH)
    ):
        print("FAIL: missing Track B diff model artifacts")
        print("Run `python3 ml/train_diff_model.py` first.")
        sys.exit(1)

    bundle = joblib.load(DEFAULT_DIFF_JOBLIB_PATH)
    portable_diff, det_version, det_threshold, metadata = load_diff_detector()
    meta_threshold = metadata.get("frozen_threshold")

    if (
        bundle is not None
        and portable_diff is not None
        and det_version == "diff-v1"
        and abs(det_threshold - meta_threshold) < 1e-6
        and isinstance(meta_threshold, (int, float))
        and 0.10 <= meta_threshold <= 0.90
        and bundle.get("feature_cols") == DIFF_FEATURE_COLS
    ):
        print(f"PASS: loaded {det_version} joblib + portable diff detector (frozen_threshold={meta_threshold})")
        passed += 1
    else:
        print("FAIL: Track B model artifacts or metadata invalid")
        failed += 1
        sys.exit(1)

    # ------------------------------------------------------------
    # TEST 2: Bit-for-bit parity between portable pure-Python diff scorer and sklearn bundle
    # ------------------------------------------------------------
    print("\n=== Test 2: Portable diff scorer parity with scikit-learn bundle ===")

    before_src = (
        "Those with a criminal record are also obviously much more likely to become homicide victims themselves. "
        "Of all homicide victims age 21 and younger in Boston from 1990 to 1994, 75% had a prior criminal record. "
        "In Philadelphia, the share was almost half."
    )
    human_surgical_after = (
        "Those with a criminal record are also more likely to become homicide victims themselves. "
        "Of all homicide victims age 21 and younger in Boston from 1990 to 1994, 75% had a prior criminal record. "
        "In Philadelphia, the share was almost half."
    )
    llm_broad_after = (
        "Studies suggest a potential correlation between prior criminal records and homicide victimization. "
        "Research conducted in Boston between 1990 and 1994 indicated that 75% of young victims had prior records, "
        "while findings from Philadelphia stated that nearly half shared similar histories."
    )
    raw_wiki_before = "'''Fixture Lake''' is clearly the greatest [[mountain lake]] in southern France.<ref>Atlas</ref>"
    raw_wiki_after = "'''Fixture Lake''' is a [[mountain lake]] located in southern France.<ref>Atlas</ref>{{cn}}"

    test_pairs = [
        ("surgical_human", before_src, human_surgical_after, False),
        ("broad_llm", before_src, llm_broad_after, False),
        ("raw_wikitext", raw_wiki_before, raw_wiki_after, True),
        ("pure_addition", "", "Fixture Lake sits below the northern village and freezes during winter.", False),
    ]

    max_diff = 0.0
    scores_by_name = {}
    for name, b_txt, a_txt, clean_flag in test_pairs:
        sk_p = score_with_joblib_bundle(bundle, b_txt, a_txt, clean_input=clean_flag)
        po_p = portable_diff.predict_score(b_txt, a_txt, clean_input=clean_flag)
        scores_by_name[name] = po_p
        diff = abs(sk_p - po_p)
        if diff > max_diff:
            max_diff = diff

    print(f"Max abs diff (joblib vs portable): {max_diff:.8f}")
    print("Probe scores:", {k: round(v, 4) for k, v in scores_by_name.items()})

    if max_diff < 1e-5:
        print("PASS: portable pure-Python diff scorer matches scikit-learn bundle to < 1e-5")
        passed += 1
    else:
        print("FAIL: portable diff scorer diverged from scikit-learn bundle")
        failed += 1

    # ------------------------------------------------------------
    # TEST 3: Surgical human edit scores lower than broad LLM rewrite + explanations work
    # ------------------------------------------------------------
    print("\n=== Test 3: Surgical human vs broad LLM rewrite ranking & explanation ===")

    explanation = portable_diff.explain(before_src, llm_broad_after, clean_input=False, top_k=5)
    print("Broad LLM diff explanation:", explanation)

    if (
        scores_by_name["surgical_human"] < meta_threshold
        and scores_by_name["broad_llm"] > scores_by_name["surgical_human"]
        and len(explanation["top_structural_features"]) == 5
        and len(explanation["ai_leaning_added_terms"]) > 0
    ):
        print("PASS: surgical human edit stayed below threshold, broad LLM rewrite ranked higher, and explanations populated")
        passed += 1
    else:
        print("FAIL: ranking or explanation check failed")
        failed += 1

    # ------------------------------------------------------------
    # TEST 4: Real base_revid disjointness, calibration, and within-size-band AUC
    # ------------------------------------------------------------
    print("\n=== Test 4: Real base_revid disjointness, calibration, and within-band AUC ===")

    splits = metadata.get("splits", {})
    tr_ids = set(splits.get("train_base_revids_list", []))
    va_ids = set(splits.get("val_base_revids_list", []))
    te_ids = set(splits.get("test_base_revids_list", []))

    wb_test = metadata.get("wetbench_test", {})
    overall = wb_test.get("overall_1to1", {})
    ci = wb_test.get("cluster_bootstrap_95ci", {})
    by_band = wb_test.get("by_size_band", {})
    band_8_24_auc = by_band.get("8–24", {}).get("roc_auc", 0.0)
    band_25_74_auc = by_band.get("25–74", {}).get("roc_auc", 0.0)

    if (
        len(tr_ids) > 0
        and len(va_ids) > 0
        and len(te_ids) > 0
        and len(tr_ids & va_ids) == 0
        and len(tr_ids & te_ids) == 0
        and len(va_ids & te_ids) == 0
        and overall.get("roc_auc", 0.0) >= 0.85
        and overall.get("brier_score", 1.0) < 0.15
        and overall.get("ece_10bin", 1.0) < 0.10
        and "roc_auc_95ci" in ci
        and band_8_24_auc >= 0.75
        and band_25_74_auc >= 0.85
    ):
        print(
            f"PASS: 0 base_revid overlap, AUC={overall['roc_auc']}, Brier={overall['brier_score']}, "
            f"ECE={overall['ece_10bin']}, 8–24 AUC={band_8_24_auc}, 25–74 AUC={band_25_74_auc}"
        )
        passed += 1
    else:
        print("FAIL: split disjointness, calibration, or within-band AUC guardrail failed")
        print("  overlaps:", len(tr_ids & va_ids), len(tr_ids & te_ids), len(va_ids & te_ids))
        print("  overall:", overall)
        print("  by_band:", by_band)
        failed += 1

    # ------------------------------------------------------------
    # TEST 5: Ablations, Track A comparison, all 4 LLMs, and sentence transfer present
    # ------------------------------------------------------------
    print("\n=== Test 5: Controlled ablations, 4 generators, and sentence transfer ===")

    struct_ablation = wb_test.get("structural_only_ablation", {})
    track_a_cmp = wb_test.get("track_a_text_only_comparison", {})
    by_gen = wb_test.get("by_generator_all_heldout", {})
    sent_transfer = wb_test.get("sentence_level_transfer_check", {})

    if (
        struct_ablation.get("roc_auc", 0.0) >= 0.80
        and track_a_cmp is not None
        and overall.get("roc_auc", 0.0) > track_a_cmp.get("roc_auc", 1.0)
        and set(by_gen.keys()) == {"gemini", "gpt", "mistral", "qwen"}
        and sent_transfer.get("n_total", 0) > 0
        and sent_transfer.get("roc_auc", 0.0) >= 0.70
    ):
        print(
            f"PASS: Track B ({overall['roc_auc']}) beat Track A zero-shot ({track_a_cmp['roc_auc']}), "
            f"B1 structural ({struct_ablation['roc_auc']}), sentence check ({sent_transfer['roc_auc']}), all 4 LLMs covered"
        )
        passed += 1
    else:
        print("FAIL: ablation, generator coverage, or sentence transfer check failed")
        print("  struct_ablation:", struct_ablation)
        print("  track_a_cmp:", track_a_cmp)
        print("  by_gen keys:", list(by_gen.keys()))
        print("  sent_transfer:", sent_transfer)
        failed += 1

    # ------------------------------------------------------------
    # TEST 6: Cleaning helper, zero-change added/removed extraction, and empty safety
    # ------------------------------------------------------------
    print("\n=== Test 6: Text cleaning, zero-change diff tokens, and empty-pair safety ===")

    cleaned_md = clean_wetbench_text("**Neutralized** paragraph with   extra spaces.")
    add_same, rem_same = extract_added_removed_text("Same prose line.", "Same prose line.")
    empty_prob = portable_diff.predict_score("", "", clean_input=True)

    if (
        cleaned_md == "Neutralized paragraph with extra spaces."
        and add_same == ""
        and rem_same == ""
        and 0.0 <= empty_prob <= 1.0
    ):
        print("PASS: markdown cleaned, zero-change tokens empty, and empty-pair scoring safe")
        passed += 1
    else:
        print("FAIL: cleaning or empty-pair check failed")
        failed += 1

    print(f"\nDone: {passed} passed, {failed} failed.")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
