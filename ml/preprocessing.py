"""
Shared text cleaning and diff feature helpers for The Edit Between.

Reuses Marta's MediaWiki markup rules from pilot_diff.py so live Wikipedia diffs
from Kafka are cleaned into plain prose before scoring with models trained on
clean datasets (GEN, MixSet, WETBench).
"""

import difflib
import re

# Match Marta's word token regex and size bands from pilot_diff.py
WORD_RE = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*", re.UNICODE)
BANDS = ("8–24", "25–74", "75+")


def count_prose_words(text):
    """Count alphabetic prose word tokens in a string."""
    if not text:
        return 0
    return len(WORD_RE.findall(text.casefold()))


def count_sentences(text):
    """Count simple sentences by splitting on ., !, or ?."""
    if not text or not text.strip():
        return 0

    parts = re.split(r"[.!?]+", text)
    total = 0
    for part in parts:
        if count_prose_words(part) > 0:
            total += 1
    return total


def get_size_band(removed_words, added_words):
    """Return the edit size band ('8–24', '25–74', '75+') or None if below 8 words."""
    size = max(int(removed_words), int(added_words))
    if size < 8:
        return None
    if size < 25:
        return BANDS[0]
    if size < 75:
        return BANDS[1]
    return BANDS[2]


def normalize_prose(text):
    """Normalize smart quotes, dashes, and Unicode whitespace so training and live text match."""
    if not text:
        return ""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ")
    return " ".join(text.split())


def clean_wikitext(raw_text, min_words_per_line=8):
    """Strip MediaWiki markup (templates, refs, links, tables, categories) into plain prose."""
    if not raw_text:
        return ""

    clean_lines = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Skip wiki headings, tables, templates, lists, and talk indentations
        if line.startswith(("=", "|", "!", "{", "}", "*", "#", ";", ":")):
            continue

        # Skip Category / File / Image links
        if "[[" in line and re.search(r"\[\[\s*(Category|File|Image):", line, re.IGNORECASE):
            continue

        # Remove HTML comments and <ref> tags
        line = re.sub(r"<!--.*?-->", " ", line)
        line = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", line, flags=re.IGNORECASE)
        line = re.sub(r"<ref\b[^>]*/>", " ", line, flags=re.IGNORECASE)

        # Remove inline {{templates}} (up to 3 passes for simple nested templates)
        for _ in range(3):
            updated = re.sub(r"\{\{[^{}]*\}\}", " ", line)
            if updated == line:
                break
            line = updated

        # Replace [[Target|Display]] -> Display, and [[Page]] -> Page
        line = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]|]+)\]\]", r"\1", line)

        # Replace [https://... label] -> label, then drop bare URLs and HTML tags
        line = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", line)
        line = re.sub(r"https?://\S+", " ", line)
        line = re.sub(r"<[^>]+>", " ", line)

        # Remove wiki bold/italic markers (''' and '')
        line = line.replace("'''", "").replace("''", "")

        # Skip broken lines with unclosed template or ref tags (matches pilot_diff.py)
        if "{{" in line or "}}" in line or "<ref" in line.lower() or "</ref" in line.lower():
            continue

        # Collapse repeated spaces and keep only lines with enough prose words
        line = " ".join(line.split())
        if count_prose_words(line) >= min_words_per_line:
            clean_lines.append(line)

    return normalize_prose(" ".join(clean_lines))


def extract_diff_features(before_text, after_text, clean_input=True, min_words_per_line=1):
    """Compute simple before-vs-after revision features for diff modeling and drift checks."""
    if clean_input:
        before_clean = clean_wikitext(before_text, min_words_per_line=min_words_per_line)
        after_clean = clean_wikitext(after_text, min_words_per_line=min_words_per_line)
    else:
        before_clean = normalize_prose(before_text)
        after_clean = normalize_prose(after_text)

    before_tokens = WORD_RE.findall(before_clean.casefold())
    after_tokens = WORD_RE.findall(after_clean.casefold())

    before_words = len(before_tokens)
    after_words = len(after_tokens)
    word_delta = after_words - before_words

    if before_words > 0:
        length_ratio = round(after_words / before_words, 4)
    else:
        length_ratio = float(after_words)

    before_chars = len(before_clean)
    after_chars = len(after_clean)
    char_delta = after_chars - before_chars

    before_sentences = count_sentences(before_clean)
    after_sentences = count_sentences(after_clean)
    sentence_delta = after_sentences - before_sentences

    # Count removed/added words using SequenceMatcher (same approach as pilot_diff.py)
    matcher = difflib.SequenceMatcher(None, before_tokens, after_tokens, autojunk=True)
    removed_words = 0
    added_words = 0
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "equal":
            removed_words += i2 - i1
            added_words += j2 - j1

    total_changed = added_words + removed_words
    if total_changed > 0:
        added_ratio = round(added_words / total_changed, 4)
    else:
        added_ratio = 0.0

    # Unique word overlap (Jaccard similarity)
    before_set = set(before_tokens)
    after_set = set(after_tokens)
    union_set = before_set | after_set
    if len(union_set) > 0:
        word_jaccard = round(len(before_set & after_set) / len(union_set), 4)
    else:
        word_jaccard = 1.0

    sequence_similarity = round(matcher.ratio(), 4)
    is_zero_change = (removed_words == 0 and added_words == 0)

    return {
        "before_clean": before_clean,
        "after_clean": after_clean,
        "before_words": before_words,
        "after_words": after_words,
        "word_delta": word_delta,
        "length_ratio": length_ratio,
        "before_chars": before_chars,
        "after_chars": after_chars,
        "char_delta": char_delta,
        "before_sentences": before_sentences,
        "after_sentences": after_sentences,
        "sentence_delta": sentence_delta,
        "removed_words": removed_words,
        "added_words": added_words,
        "added_ratio": added_ratio,
        "word_jaccard": word_jaccard,
        "sequence_similarity": sequence_similarity,
        "is_zero_change": is_zero_change,
        "size_band": get_size_band(removed_words, added_words),
    }
