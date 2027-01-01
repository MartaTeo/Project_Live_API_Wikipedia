"""
Simple offline test script for ml/preprocessing.py.
Checks MediaWiki markup cleaning, clean-prose passthrough, size bands,
before/after diff features, and wikitext edge cases step by step.

Run from the repo root:
    python3 ml/test_preprocessing.py
"""

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import (
    clean_wikitext,
    count_prose_words,
    count_sentences,
    extract_diff_features,
    get_size_band,
)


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
        and feats["log_length_ratio"] > 0.0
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

    # ------------------------------------------------------------
    # TEST 6: Multiline refs/comments and unclosed <ref> lines
    # ------------------------------------------------------------
    print("\n=== Test 6: Multiline refs/comments and unclosed ref guard ===")

    multiline_wiki = (
        "He won the regional cycling championship in southern France during the summer.<ref name=\"nyt\">\n"
        "Smith, John (1999). New York Times archive citation details here.\n"
        "Retrieved 2025-01-01.\n"
        "</ref>\n"
        "<!-- Start of hidden editor comment\n"
        "Middle hidden line that has plenty of words and must never appear\n"
        "End of hidden comment -->\n"
        "<ref name=\"unclosed\">Author (2020). Unclosed citation line with many words that must be skipped.\n"
        "Trailing orphan citation text with many words that ends in a closing tag.</ref>\n"
    )
    cleaned_multi = clean_wikitext(multiline_wiki)
    print("Cleaned multiline:", repr(cleaned_multi))

    if (
        cleaned_multi == "He won the regional cycling championship in southern France during the summer."
        and "New York Times" not in cleaned_multi
        and "Middle hidden line" not in cleaned_multi
        and "Unclosed citation" not in cleaned_multi
        and "Trailing orphan" not in cleaned_multi
    ):
        print("PASS: multiline refs/comments stripped and unclosed <ref> lines skipped cleanly")
        passed += 1
    else:
        print("FAIL: multiline or unclosed ref/comment leaked into prose")
        failed += 1

    # ------------------------------------------------------------
    # TEST 7: HTML-with-URL, math < >, inline File/Category, multi-pipe, possessive italics
    # ------------------------------------------------------------
    print("\n=== Test 7: HTML-with-URL, math, inline File/Category, and possessives ===")

    html_url_line = (
        'The lake <a href="https://example.org">lies below the northern village</a> '
        "and freezes completely every winter."
    )
    math_line = "When temperature x < 5 and wind speed y > 3 the surface freezes quickly."
    bare_url_line = "The report [https://example.org] describes several alpine lakes across the northern valley."
    inline_file_line = (
        "[[File:Lake.jpg|thumb|View of [[Fixture Lake]]]] "
        "Fixture Lake sits in a [[Target|First|mountain valley]] near the village.[[Category:Lakes]]"
    )
    possessive_line = "According to ''The Times'''s report, the alpine village grew steadily during the winter."

    out_html = clean_wikitext(html_url_line)
    out_math = clean_wikitext(math_line)
    out_bare = clean_wikitext(bare_url_line)
    out_file = clean_wikitext(inline_file_line)
    out_poss = clean_wikitext(possessive_line)

    print("  HTML+URL  :", out_html)
    print("  Math      :", out_math)
    print("  Bare URL  :", out_bare)
    print("  InlineFile:", out_file)
    print("  Possessive:", out_poss)

    if (
        out_html == "The lake lies below the northern village and freezes completely every winter."
        and "x < 5 and wind speed y > 3" in out_math
        and "[" not in out_bare
        and "describes several alpine lakes" in out_bare
        and out_file == "Fixture Lake sits in a mountain valley near the village."
        and "The Times's report" in out_poss
    ):
        print("PASS: HTML-with-URL, math inequalities, bare URLs, inline files/categories, and possessives handled cleanly")
        passed += 1
    else:
        print("FAIL: one or more wikitext edge cases failed")
        failed += 1

    # ------------------------------------------------------------
    # TEST 8: Bounded length_ratio and symmetric log_length_ratio
    # ------------------------------------------------------------
    print("\n=== Test 8: Bounded length_ratio and symmetric log_length_ratio ===")

    fifty_words = " ".join(["lake"] * 50)
    add_feats = extract_diff_features("", fifty_words, clean_input=False)
    del_feats = extract_diff_features(fifty_words, "", clean_input=False)
    empty_feats = extract_diff_features("", "", clean_input=False)

    print(
        f"  pure add : length_ratio={add_feats['length_ratio']}, log_length_ratio={add_feats['log_length_ratio']}"
    )
    print(
        f"  pure del : length_ratio={del_feats['length_ratio']}, log_length_ratio={del_feats['log_length_ratio']}"
    )
    print(
        f"  both empty: length_ratio={empty_feats['length_ratio']}, log_length_ratio={empty_feats['log_length_ratio']}"
    )

    if (
        add_feats["length_ratio"] == 10.0
        and del_feats["length_ratio"] < 0.1
        and empty_feats["length_ratio"] == 1.0
        and empty_feats["log_length_ratio"] == 0.0
        and add_feats["log_length_ratio"] == -del_feats["log_length_ratio"]
        and add_feats["log_length_ratio"] > 0.0
    ):
        print("PASS: length_ratio is capped cleanly and log_length_ratio is exact symmetric around 0.0")
        passed += 1
    else:
        print("FAIL: length_ratio or log_length_ratio bounds failed")
        failed += 1

    # ------------------------------------------------------------
    # TEST 9: Self-closing <ref name="a"/> must keep the sentence after it
    # ------------------------------------------------------------
    print("\n=== Test 9: Reused self-closing reference and HTML entities ===")

    reused_ref = (
        'The lake was formed by a glacier.<ref name="a"/> It was first surveyed in 1894 '
        "by French engineers.<ref>Smith 1901</ref> It is 5&nbsp;km long."
    )
    cleaned_reused = clean_wikitext(reused_ref, min_words_per_line=1)
    expected_reused = (
        "The lake was formed by a glacier. It was first surveyed in 1894 "
        "by French engineers. It is 5 km long."
    )
    print("  Cleaned:", cleaned_reused)

    if cleaned_reused == expected_reused:
        print("PASS: sentence after self-closing <ref/> kept and &nbsp; decoded cleanly")
        passed += 1
    else:
        print("FAIL: reused ref or HTML entity check failed:", repr(cleaned_reused))
        failed += 1

    print(f"\nDone: {passed} passed, {failed} failed.")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
