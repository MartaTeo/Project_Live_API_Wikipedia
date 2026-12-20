"""
Offline verification tests for Track A (ml/train_text_baseline.py, ml/ai_detector.joblib,
and ml/model_metadata.json). Runs completely locally with no Hugging Face download.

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
from train_text_baseline import (
    METADATA_OUT_PATH,
    MODEL_OUT_PATH,
    clean_corpus_text,
    explain_text_prediction,
)


def main():
    passed = 0
    failed = 0

    # ------------------------------------------------------------
    # TEST 1: Saved model and metadata exist and load cleanly
    # ------------------------------------------------------------
    print("=== Test 1: Load saved model and metadata ===")

    if os.path.exists(MODEL_OUT_PATH) and os.path.exists(METADATA_OUT_PATH):
        model = joblib.load(MODEL_OUT_PATH)
        with open(METADATA_OUT_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        threshold = metadata.get("frozen_threshold")
        version = metadata.get("model_version")
        if (
            model is not None
            and version == "tfidf-v1"
            and isinstance(threshold, (int, float))
            and 0.2 <= threshold <= 0.9
        ):
            print(f"PASS: loaded {version} model and metadata (frozen_threshold={threshold})")
            passed += 1
        else:
            print("FAIL: unexpected model version or threshold in metadata")
            failed += 1
            return sys.exit(1)
    else:
        print("FAIL: ml/ai_detector.joblib or ml/model_metadata.json is missing")
        print("Run `python3 ml/train_text_baseline.py` first.")
        sys.exit(1)

    # ------------------------------------------------------------
    # TEST 2: Inference on cleaned Wikipedia prose, raw wikitext, and empty input
    # ------------------------------------------------------------
    print("\n=== Test 2: Model scoring on prose, cleaned wikitext, and edge cases ===")

    plain_human_like = (
        "Fixture Lake is a small mountain lake located in southern France. "
        "It was first mapped in 1894 and was the main water source for the village."
    )
    ai_style_rewrite = (
        "Fixture Lake stands as a notable testament to the region's natural legacy, "
        "offering a unique journey through significant alpine habitats including "
        "diverse seasonal ecosystems that remain renowned among visitors."
    )
    raw_wikitext = (
        "== Geography ==\n"
        "'''Fixture Lake''' is a small [[glacial lake|mountain lake]] in France.<ref>Atlas</ref>\n"
        "[[Category:Lakes of France]]"
    )
    cleaned_wiki = clean_wikitext(raw_wikitext, min_words_per_line=1)

    score_human = float(model.predict_proba([plain_human_like])[0][1])
    score_ai = float(model.predict_proba([ai_style_rewrite])[0][1])
    score_wiki = float(model.predict_proba([cleaned_wiki])[0][1])
    score_empty = float(model.predict_proba([""])[0][1])

    print(
        f"Scores -> human_like={score_human:.4f}, ai_style={score_ai:.4f}, "
        f"cleaned_wiki={score_wiki:.4f}, empty={score_empty:.4f}"
    )

    if (
        0.0 <= score_human <= 1.0
        and 0.0 <= score_ai <= 1.0
        and 0.0 <= score_wiki <= 1.0
        and 0.0 <= score_empty <= 1.0
        and score_ai > score_human
    ):
        print("PASS: valid probabilities returned and AI-style passage scored above factual prose")
        passed += 1
    else:
        print("FAIL: unexpected prediction scores")
        failed += 1

    # ------------------------------------------------------------
    # TEST 3: Guardrails against data leakage and shortcut artifacts
    # ------------------------------------------------------------
    print("\n=== Test 3: Split integrity, metrics, and leak-free top features ===")

    splits = metadata.get("splits", {})
    gen_test = metadata.get("gen_test", {})
    gen_overall = gen_test.get("overall", {})
    mixset = metadata.get("mixset_transfer", {})
    top_features = metadata.get("top_features", {})

    top_term_strings = []
    for group_key in ("ai_leaning", "human_leaning"):
        for item in top_features.get(group_key, []):
            top_term_strings.append(item["term"].lower())

    forbidden_leaks = ["analysiswe need", "assistantfinal", "references", "external links"]
    found_leaks = []
    for bad in forbidden_leaks:
        if bad in top_term_strings:
            found_leaks.append(bad)

    has_breakdowns = (
        len(gen_test.get("by_target_ratio", {})) >= 3
        and len(gen_test.get("by_edit_category", {})) >= 5
        and len(gen_test.get("by_size_band", {})) >= 1
    )
    has_mixset = (
        "pure_human_hwt" in mixset
        and "direct_ai_rewrites" in mixset
        and "human_revised_ai" in mixset
        and len(mixset["human_revised_ai"].get("lowest_scoring_examples", [])) >= 1
    )

    if (
        splits.get("disjoint_prompt_ids") is True
        and len(found_leaks) == 0
        and gen_overall.get("roc_auc", 0.0) >= 0.80
        and gen_overall.get("n_total", 0) > 0
        and has_breakdowns
        and has_mixset
    ):
        print(
            f"PASS: disjoint prompt_ids verified, 0 CoT/footer leaks in top features, "
            f"GEN test AUC={gen_overall['roc_auc']}, MixSet transfer present"
        )
        passed += 1
    else:
        print("FAIL: metadata guardrail check failed")
        print("  disjoint_prompt_ids:", splits.get("disjoint_prompt_ids"))
        print("  found_leaks:", found_leaks)
        print("  gen_overall:", gen_overall)
        print("  has_breakdowns:", has_breakdowns, "has_mixset:", has_mixset)
        failed += 1

    # ------------------------------------------------------------
    # TEST 4: Drift baseline stats are present and valid
    # ------------------------------------------------------------
    print("\n=== Test 4: Drift baseline statistics ===")

    drift = metadata.get("drift_baseline", {})
    vocab_size = drift.get("vocab_size", 0)
    oov_rate = drift.get("gen_test_oov_rate", -1.0)
    human_scores = drift.get("gen_test_human_scores", {})
    ai_scores = drift.get("gen_test_ai_scores", {})

    if (
        vocab_size > 1000
        and 0.0 <= oov_rate <= 1.0
        and "mean" in human_scores
        and "std" in human_scores
        and "p50" in human_scores
        and ai_scores.get("mean", 0.0) > human_scores.get("mean", 1.0)
    ):
        print(
            f"PASS: drift baseline ready (vocab={vocab_size}, oov={oov_rate}, "
            f"human_mean={human_scores['mean']}, ai_mean={ai_scores['mean']})"
        )
        passed += 1
    else:
        print("FAIL: drift baseline fields missing or invalid")
        failed += 1

    # ------------------------------------------------------------
    # TEST 5: Top contributing term explanation helper
    # ------------------------------------------------------------
    print("\n=== Test 5: Explanation helper (top contributing terms) ===")

    explanation = explain_text_prediction(model, ai_style_rewrite, top_k=5)
    empty_explanation = explain_text_prediction(model, "", top_k=5)
    print("AI-style explanation:", explanation)

    if (
        len(explanation["ai_leaning_terms"]) > 0
        and empty_explanation["ai_leaning_terms"] == []
        and empty_explanation["human_leaning_terms"] == []
    ):
        print("PASS: explanation helper returned ranked terms and handled empty text cleanly")
        passed += 1
    else:
        print("FAIL: explanation helper returned unexpected output")
        failed += 1

    # ------------------------------------------------------------
    # TEST 6: Corpus cleaning helper strips CoT prefixes and footers
    # ------------------------------------------------------------
    print("\n=== Test 6: Corpus cleaning helper (CoT and Wikipedia footers) ===")

    cot_sample = (
        "analysisWe need to revise 30% of the text. Let's rewrite carefully."
        "assistantfinalFixture Lake is a notable alpine lake located in France."
    )
    cleaned_cot, cot_flags = clean_corpus_text(cot_sample, is_ai=True)

    truncated_cot = "analysisWe need to revise 30% of the text and never reached the final answer"
    cleaned_trunc, trunc_flags = clean_corpus_text(truncated_cot, is_ai=True)

    footer_sample = (
        "Fixture Lake is a small mountain lake located below the northern village in France. "
        "It freezes over during the winter months and supports several species of migrating birds "
        "that gather along the reed beds.\n\n"
        "References\n\n"
        "External links\n"
        "Lakes of France\n"
    )
    cleaned_footer, footer_flags = clean_corpus_text(footer_sample, is_ai=False)

    if (
        cleaned_cot == "Fixture Lake is a notable alpine lake located in France."
        and cot_flags["stripped_cot"] is True
        and cleaned_trunc == ""
        and trunc_flags["dropped_truncated_cot"] is True
        and "References" not in cleaned_footer
        and "External links" not in cleaned_footer
        and "Lakes of France" not in cleaned_footer
        and footer_flags["stripped_footer"] is True
    ):
        print("PASS: CoT prefix stripped, truncated CoT dropped, and Wikipedia footer stripped")
        passed += 1
    else:
        print("FAIL: clean_corpus_text did not clean expected artifacts")
        print("  cleaned_cot:", repr(cleaned_cot), cot_flags)
        print("  cleaned_trunc:", repr(cleaned_trunc), trunc_flags)
        print("  cleaned_footer:", repr(cleaned_footer), footer_flags)
        failed += 1

    print(f"\nDone: {passed} passed, {failed} failed.")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
