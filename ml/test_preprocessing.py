"""
Simple offline test script for ml/preprocessing.py.
Checks MediaWiki markup cleaning, clean-prose passthrough, size bands,
and before/after diff feature extraction step by step.

Run from the repo root:
    python3 ml/test_preprocessing.py
"""

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import clean_wikitext, count_prose_words, count_sentences, extract_diff_features, get_size_band


def main():
    passed = 0
    failed = 0

    # ------------------------------------------------------------
    # TEST 1: Clean raw MediaWiki wikitext into plain prose
    # ------------------------------------------------------------
    print("=== Test 1: Wikitext cleanup ===")

    raw_wiki = "\n".join([
        "== History ==",
        "| population = 1200",
        "[[Category:Lakes of France]]",
        "'''Fixture Lake''' is a small [[glacial lake|mountain lake]] located below the northern village.<ref>Local Atlas 2020</ref>{{citation needed}}",
        "In winter, migrating birds gather near [https://example.org the reed beds] for shelter.<!-- hidden note -->",
        "Broken line with unclosed {{template that should be skipped completely here",
    ])

    cleaned = clean_wikitext(raw_wiki)
    print("Cleaned:", cleaned)

    if (
        "Fixture Lake is a small mountain lake located below the northern village." in cleaned
        and "In winter, migrating birds gather near the reed beds for shelter." in cleaned
        and "==" not in cleaned
        and "[[" not in cleaned
        and "{{" not in cleaned
        and "<ref" not in cleaned
        and "Category" not in cleaned
        and "hidden note" not in cleaned
        and "Broken line" not in cleaned
        and "'''" not in cleaned
    ):
        print("PASS: MediaWiki headings, tables, categories, links, refs, templates, and comments cleaned properly")
        passed += 1
    else:
        print("FAIL: wikitext cleanup output was unexpected")
        failed += 1

    # ------------------------------------------------------------
    # TEST 2: Clean prose passthrough and empty/short inputs
    # ------------------------------------------------------------
    print("\n=== Test 2: Clean prose passthrough and empty input ===")

    clean_passage = "The lake lies below the village and freezes over during the coldest months."
    out_clean = clean_wikitext(clean_passage)
    out_empty = clean_wikitext("")
    out_none = clean_wikitext(None)
    out_short_default = clean_wikitext("Short line.")
    out_short_keep = clean_wikitext("Short line.", min_words_per_line=1)

    if (
        out_clean == clean_passage
        and out_empty == ""
        and out_none == ""
        and out_short_default == ""
        and out_short_keep == "Short line."
        and count_prose_words(clean_passage) == 13
        and count_sentences(clean_passage) == 1
    ):
        print("PASS: clean prose passed through unchanged and empty/short inputs handled cleanly")
        passed += 1
    else:
        print("FAIL: passthrough or empty-input check failed")
        print("out_clean:", repr(out_clean))
        print("out_short_default:", repr(out_short_default))
        print("out_short_keep:", repr(out_short_keep))
        failed += 1

    # ------------------------------------------------------------
    # TEST 3: Size-band boundaries (matches pilot_diff.py)
    # ------------------------------------------------------------
    print("\n=== Test 3: Size-band boundaries ===")

    if (
        get_size_band(0, 7) is None
        and get_size_band(0, 8) == "8–24"
        and get_size_band(24, 0) == "8–24"
        and get_size_band(0, 25) == "25–74"
        and get_size_band(74, 10) == "25–74"
        and get_size_band(0, 75) == "75+"
    ):
        print("PASS: size bands match pilot_diff.py boundaries (8–24, 25–74, 75+)")
        passed += 1
    else:
        print("FAIL: size band boundaries did not match")
        failed += 1

    # ------------------------------------------------------------
    # TEST 4: Diff features on Fixture Lake replay example
    # ------------------------------------------------------------
    print("\n=== Test 4: Diff feature extraction (Fixture Lake example) ===")

    before_txt = "The lake lies below the village and freezes over during the coldest months."
    after_txt = (
        "The lake lies below the village and freezes over during the coldest months. "
        "Migrating birds gather at the northern shore where the reed beds provide shelter."
    )
    feats = extract_diff_features(before_txt, after_txt)
    print("Features:", feats)

    if (
        feats["before_words"] == 13
        and feats["after_words"] == 26
        and feats["word_delta"] == 13
        and feats["removed_words"] == 0
        and feats["added_words"] == 13
        and feats["before_sentences"] == 1
        and feats["after_sentences"] == 2
        and feats["sentence_delta"] == 1
        and feats["size_band"] == "8–24"
        and feats["is_zero_change"] is False
        and 0.0 < feats["word_jaccard"] < 1.0
        and 0.0 < feats["sequence_similarity"] < 1.0
    ):
        print("PASS: diff features matched exact word counts, sentence delta, size band, and overlap")
        passed += 1
    else:
        print("FAIL: diff features did not match expected values")
        failed += 1

    # ------------------------------------------------------------
    # TEST 5: Zero-change revision detection (WETBench hygiene)
    # ------------------------------------------------------------
    print("\n=== Test 5: Zero-change revision detection ===")

    same_before = "The lake lies below the village.{{cn}}"
    same_after = "The lake lies below the village."
    zero_feats = extract_diff_features(same_before, same_after, clean_input=True)

    if (
        zero_feats["is_zero_change"] is True
        and zero_feats["removed_words"] == 0
        and zero_feats["added_words"] == 0
        and zero_feats["word_jaccard"] == 1.0
        and zero_feats["sequence_similarity"] == 1.0
        and zero_feats["size_band"] is None
    ):
        print("PASS: markup-only edit cleanly detected as is_zero_change=True")
        passed += 1
    else:
        print("FAIL: zero-change detection failed")
        print("zero_feats:", zero_feats)
        failed += 1

    print(f"\nDone: {passed} passed, {failed} failed.")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
