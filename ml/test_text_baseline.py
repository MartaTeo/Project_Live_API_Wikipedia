"""
Strict offline verification tests for Track A (ml/train_text_baseline.py, ml/scorer.py,
ml/ai_detector.joblib, ml/ai_detector_portable.json.gz, and ml/model_metadata.json).
Runs completely locally with no Hugging Face download.

Run from the repo root:
    python3 ml/test_text_baseline.py
"""

import json
import os
import sys

import joblib

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import clean_wikitext
from scorer import DEFAULT_PORTABLE_PATH, load_detector
from train_text_baseline import (
    METADATA_OUT_PATH,
    MODEL_OUT_PATH,
    clean_corpus_text,
    compute_oov_rate,
    explain_text_prediction,
)


def main():
    passed = 0
    failed = 0

    # ------------------------------------------------------------
    # TEST 1: Saved joblib, portable model, and metadata exist & load cleanly
    # ------------------------------------------------------------
    print("=== Test 1: Load saved joblib, portable model, and metadata ===")

    if not (
        os.path.exists(MODEL_OUT_PATH)
        and os.path.exists(DEFAULT_PORTABLE_PATH)
        and os.path.exists(METADATA_OUT_PATH)
    ):
        print("FAIL: missing ml/ai_detector.joblib, ml/ai_detector_portable.json.gz, or ml/model_metadata.json")
        print("Run `python3 ml/train_text_baseline.py` first.")
        sys.exit(1)

    pipe = joblib.load(MODEL_OUT_PATH)
    portable_detector, det_version, det_threshold, metadata = load_detector()
    threshold = metadata.get("frozen_threshold")
    intercept = float(pipe.named_steps["clf"].intercept_[0])

    if (
        pipe is not None
        and portable_detector is not None
        and det_version == "tfidf-v1"
        and abs(det_threshold - threshold) < 1e-6
        and isinstance(threshold, (int, float))
        and 0.10 <= threshold <= 0.90
        and abs(intercept) < 1.0
    ):
        print(
            f"PASS: loaded {det_version} joblib + portable model "
            f"(frozen_threshold={threshold}, intercept={intercept:.4f})"
        )
        passed += 1
    else:
        print(
            f"FAIL: invalid model/threshold/intercept "
            f"(version={det_version}, threshold={threshold}, intercept={intercept:.4f})"
        )
        failed += 1
        sys.exit(1)

    # ------------------------------------------------------------
    # TEST 2: Short factual Wikipedia prose & empty text must NOT trigger AI alerts
    # ------------------------------------------------------------
    print("\n=== Test 2: Short factual Wikipedia prose, replay fixture, and empty guard ===")

    plain_factual = (
        "Fixture Lake is a small mountain lake located in southern France. "
        "It was first mapped in 1894 and was the main water source for the village."
    )
    replay_fixture_line = (
        "The lake lies below the village and freezes over during the coldest months. "
        "Migrating birds gather at the northern shore where the reed beds provide shelter."
    )
    raw_wikitext = (
        "== Geography ==\n"
        "'''Fixture Lake''' is a small [[glacial lake|mountain lake]] in France.<ref>Atlas</ref>\n"
        "[[Category:Lakes of France]]"
    )
    cleaned_wiki = clean_wikitext(raw_wikitext, min_words_per_line=1)

    # Natural rewritten paragraph (not stuffed with top-20 keywords)
    natural_rewrite = (
        "Nestled beneath the northern slopes of the valley, Fixture Lake serves as an enduring "
        "ecological refuge throughout the changing seasons. Every winter, migratory waterfowl "
        "converge along its sheltered reed beds, highlighting the fragile balance between "
        "local conservation efforts and shifting alpine weather patterns."
    )

    score_factual = float(pipe.predict_proba([plain_factual])[0][1])
    score_replay = float(pipe.predict_proba([replay_fixture_line])[0][1])
    score_wiki = float(pipe.predict_proba([cleaned_wiki])[0][1])
    score_empty = float(pipe.predict_proba([""])[0][1])
    score_rewrite = float(pipe.predict_proba([natural_rewrite])[0][1])

    print(
        f"Scores (thr={threshold}) -> factual={score_factual:.4f}, replay={score_replay:.4f}, "
        f"cleaned_wiki={score_wiki:.4f}, empty={score_empty:.4f}, rewrite={score_rewrite:.4f}"
    )

    if (
        score_factual < threshold
        and score_replay < threshold
        and score_wiki < threshold
        and score_empty < threshold
        and score_rewrite > score_factual
    ):
        print("PASS: short factual Wikipedia lines & empty text stay below threshold; rewrite scores higher")
        passed += 1
    else:
        print("FAIL: short factual text or empty text crossed threshold, or rewrite did not score higher")
        failed += 1

    # ------------------------------------------------------------
    # TEST 3: Pure-Python portable scorer matches scikit-learn Pipeline exactly
    # ------------------------------------------------------------
    print("\n=== Test 3: Portable scorer bit-for-bit parity with scikit-learn ===")

    probe_texts = [plain_factual, replay_fixture_line, cleaned_wiki, natural_rewrite, ""]
    max_diff = 0.0
    for txt in probe_texts:
        sk_prob = float(pipe.predict_proba([txt])[0][1])
        port_prob = portable_detector.predict_score(txt)
        diff = abs(sk_prob - port_prob)
        if diff > max_diff:
            max_diff = diff

    sk_exp = explain_text_prediction(pipe, natural_rewrite, top_k=5)
    port_exp = portable_detector.explain(natural_rewrite, top_k=5)
    empty_exp = portable_detector.explain("", top_k=5)

    print(f"Max abs probability diff (joblib vs portable): {max_diff:.8f}")
    if (
        max_diff < 1e-5
        and sk_exp == port_exp
        and len(port_exp["ai_leaning_terms"]) > 0
        and empty_exp["ai_leaning_terms"] == []
        and empty_exp["human_leaning_terms"] == []
    ):
        print("PASS: portable pure-Python scorer matches scikit-learn scores & explanations exactly")
        passed += 1
    else:
        print("FAIL: portable scorer diverged from scikit-learn Pipeline")
        print("  sk_exp  :", sk_exp)
        print("  port_exp:", port_exp)
        failed += 1

    # ------------------------------------------------------------
    # TEST 4: Real prompt_id disjointness, leak-free features, calibration & short-text FPR
    # ------------------------------------------------------------
    print("\n=== Test 4: Real prompt_id disjointness, calibration, and short-snippet FPR ===")

    splits = metadata.get("splits", {})
    tr_ids = set(splits.get("train_prompt_ids_list", []))
    va_ids = set(splits.get("val_prompt_ids_list", []))
    te_ids = set(splits.get("test_prompt_ids_list", []))

    gen_test = metadata.get("gen_test", {})
    gen_overall = gen_test.get("overall", {})
    gen_ci = gen_test.get("cluster_bootstrap_95ci", {})
    short_eval = gen_test.get("short_snippet_eval", {})
    fpr_15w = short_eval.get("15_words", {}).get("human_fpr", 1.0)
    fpr_40w = short_eval.get("40_words", {}).get("human_fpr", 1.0)

    top_term_strings = []
    for group_key in ("ai_leaning", "human_leaning"):
        for item in metadata.get("top_features", {}).get(group_key, []):
            top_term_strings.append(item["term"].lower())

    forbidden_leaks = ["analysiswe need", "assistantfinal", "references", "external links"]
    found_leaks = [bad for bad in forbidden_leaks if bad in top_term_strings]

    if (
        len(tr_ids) > 0
        and len(va_ids) > 0
        and len(te_ids) > 0
        and len(tr_ids & va_ids) == 0
        and len(tr_ids & te_ids) == 0
        and len(va_ids & te_ids) == 0
        and len(found_leaks) == 0
        and gen_overall.get("roc_auc", 0.0) >= 0.85
        and gen_overall.get("brier_score", 1.0) < 0.20
        and "roc_auc_95ci" in gen_ci
        and fpr_15w <= 0.15
        and fpr_40w <= 0.15
    ):
        print(
            f"PASS: 0 real prompt_id overlap, 0 leaks, GEN AUC={gen_overall['roc_auc']}, "
            f"Brier={gen_overall['brier_score']}, 15w-FPR={fpr_15w}, 40w-FPR={fpr_40w}"
        )
        passed += 1
    else:
        print("FAIL: split/leak/calibration/short-FPR guardrail failed")
        print("  overlaps:", len(tr_ids & va_ids), len(tr_ids & te_ids), len(va_ids & te_ids))
        print("  found_leaks:", found_leaks)
        print("  gen_overall:", gen_overall)
        print("  short_eval:", short_eval)
        failed += 1

    # ------------------------------------------------------------
    # TEST 5: MixSet deduplication, paired deltas, cross-genre caveat & test-only check
    # ------------------------------------------------------------
    print("\n=== Test 5: MixSet transfer structure, deduplication, and paired deltas ===")

    mixset = metadata.get("mixset_transfer", {})
    hu_rev = mixset.get("human_revised_ai", {})
    pure_mgt = mixset.get("pure_mgt_before_human_revision", {})
    paired_delta = hu_rev.get("paired_changed_only", {})
    test_only = mixset.get("mixset_test_only_check", {})

    if (
        hu_rev.get("duplicates_removed", 0) > 0
        and "mean_score_delta" in paired_delta
        and "genre_mismatch_warning" in hu_rev
        and "cross_genre_auc_vs_mixset_hwt" in pure_mgt
        and "hwt_fpr" in test_only
        and len(hu_rev.get("lowest_scoring_examples", [])) >= 1
    ):
        print(
            f"PASS: MixSet deduplicated ({hu_rev['duplicates_removed']} dupes removed), "
            f"paired delta={paired_delta['mean_score_delta']:+.4f}, "
            f"HWT FPR={mixset['pure_human_hwt']['fpr']}"
        )
        passed += 1
    else:
        print("FAIL: MixSet metadata is missing required rigor fields")
        failed += 1

    # ------------------------------------------------------------
    # TEST 6: Exact OOV tokenizer parity and drift baseline
    # ------------------------------------------------------------
    print("\n=== Test 6: Exact OOV tokenizer parity and drift baseline ===")

    sample_oov_text = "He was born in a small village and became a well-known historian."
    sk_oov = compute_oov_rate(pipe.named_steps["tfidf"], [sample_oov_text])
    port_oov = portable_detector.compute_oov_rate(sample_oov_text)
    drift = metadata.get("drift_baseline", {})

    print(
        f"OOV on sample sentence -> sklearn={sk_oov}, portable={port_oov} | "
        f"GEN baseline OOV={drift.get('gen_test_oov_rate')}"
    )
    if (
        abs(sk_oov - port_oov) < 1e-4
        and sk_oov < 0.15
        and drift.get("vocab_size", 0) > 1000
        and 0.0 < drift.get("gen_test_oov_rate", 0.0) < 0.25
        and drift.get("gen_test_ai_scores", {}).get("mean", 0.0)
        > drift.get("gen_test_human_scores", {}).get("mean", 1.0)
    ):
        print("PASS: OOV tokenizer matches TfidfVectorizer exactly and drift baseline is valid")
        passed += 1
    else:
        print("FAIL: OOV tokenizer mismatch or invalid drift baseline")
        failed += 1

    # ------------------------------------------------------------
    # TEST 7: Corpus cleaning (CoT, safe 'Analysis of...', standalone & inline footers)
    # ------------------------------------------------------------
    print("\n=== Test 7: Corpus cleaning (CoT, safe Analysis title, inline footers) ===")

    cot_sample = (
        "analysisWe need to revise 30% of the text."
        "assistantfinalFixture Lake is a notable alpine lake located in France."
    )
    cleaned_cot, cot_flags = clean_corpus_text(cot_sample, is_ai=True)

    trunc_cot = "analysisWe need to revise 30% of the text and stopped early"
    cleaned_trunc, trunc_flags = clean_corpus_text(trunc_cot, is_ai=True)

    legit_analysis = (
        "Analysis of alpine lake temperatures shows a steady seasonal cycle across "
        "northern mountain basins in Europe over the last century."
    )
    cleaned_legit, legit_flags = clean_corpus_text(legit_analysis, is_ai=True)

    inline_footer_text = (
        "Fixture Lake is a mountain lake located in southern France that was first surveyed "
        "in the late nineteenth century and supplies water to several farms across the northern valley. "
        "References External links Lakes of France Alpine geography"
    )
    cleaned_inline, inline_flags = clean_corpus_text(inline_footer_text, is_ai=True)

    if (
        cleaned_cot == "Fixture Lake is a notable alpine lake located in France."
        and cot_flags["stripped_cot"] is True
        and cleaned_trunc == ""
        and trunc_flags["dropped_truncated_cot"] is True
        and cleaned_legit == legit_analysis
        and legit_flags["dropped_truncated_cot"] is False
        and "References" not in cleaned_inline
        and "External links" not in cleaned_inline
        and inline_flags["stripped_footer"] is True
    ):
        print("PASS: CoT stripped, 'Analysis of...' preserved, and inline footers cleaned cleanly")
        passed += 1
    else:
        print("FAIL: clean_corpus_text failed on one of the cases")
        print("  cleaned_legit :", repr(cleaned_legit), legit_flags)
        print("  cleaned_inline:", repr(cleaned_inline), inline_flags)
        failed += 1

    # ------------------------------------------------------------
    # TEST 8: Zero off-by-1 accounting check in dataset_cleaning
    # ------------------------------------------------------------
    print("\n=== Test 8: Zero off-by-1 accounting in dataset_cleaning ===")

    cs = metadata.get("dataset_cleaning", {})
    edit_sum = (
        cs.get("ai_edited_truncated_cot_dropped", 0)
        + cs.get("ai_edited_empty_or_short_dropped", 0)
        + cs.get("ai_edited_kept", 0)
    )
    gen_sum = (
        cs.get("ai_generated_truncated_cot_dropped", 0)
        + cs.get("ai_generated_empty_or_short_dropped", 0)
        + cs.get("ai_generated_kept", 0)
    )

    if (
        edit_sum == cs.get("ai_edited_total_raw", -1)
        and gen_sum == cs.get("ai_generated_total_raw", -1)
        and "ai_generated_footers_stripped" in cs
    ):
        print(
            f"PASS: exact row accounting verified "
            f"(ai_edited={edit_sum}, ai_generated={gen_sum})"
        )
        passed += 1
    else:
        print("FAIL: dataset_cleaning counts do not reconcile exactly")
        print("  cs:", cs)
        failed += 1

    print(f"\nDone: {passed} passed, {failed} failed.")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
