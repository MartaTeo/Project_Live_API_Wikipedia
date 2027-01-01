"""
Shared text cleaning and diff feature helpers for The Edit Between.

Follows Marta's MediaWiki markup rules from pilot_diff.py (with extra guards for
multiline refs/comments, HTML-with-URL tags, inline files/categories, and bounded
diff ratios) so live Wikipedia diffs from Kafka are cleaned into plain prose before
scoring with models trained on clean datasets (GEN, MixSet, WETBench).
"""

import difflib
import html
import math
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

    # Strip complete multiline HTML comments and <ref> blocks before splitting lines.
    # Remove self-closing <ref name="a"/> first so it cannot swallow text up to a later </ref>.
    text = re.sub(r"<!--.*?-->", " ", raw_text, flags=re.DOTALL)
    text = re.sub(r"<ref\b[^>]*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", text, flags=re.IGNORECASE | re.DOTALL)

    clean_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Skip wiki headings, tables, templates, lists, and talk indentations
        if line.startswith(("=", "|", "!", "{", "}", "*", "#", ";", ":")):
            continue

        # Skip broken lines with unclosed <ref> / </ref> or HTML comments BEFORE stripping HTML tags
        lower_line = line.lower()
        if "<ref" in lower_line or "</ref" in lower_line or "<!--" in line or "-->" in line:
            continue

        # Remove inline {{templates}} (up to 3 passes for simple nested templates)
        for _ in range(3):
            updated = re.sub(r"\{\{[^{}]*\}\}", " ", line)
            if updated == line:
                break
            line = updated

        # Skip broken lines with unclosed {{ or }} template markers
        if "{{" in line or "}}" in line:
            continue

        # Replace normal [[Target|Display]] and multi-pipe [[A|B|Display]] first,
        # then remove [[Category:...]], [[File:...]], and [[Image:...]] tags cleanly
        # without discarding surrounding prose on the same line
        for _ in range(2):
            line = re.sub(
                r"\[\[(?!(?:Category|File|Image)\s*:)(?:[^\[\]|]+\|)*([^\[\]|]+)\]\]",
                r"\1",
                line,
                flags=re.IGNORECASE,
            )
            line = re.sub(
                r"\[\[\s*(?:Category|File|Image):[^\[\]]*\]\]",
                " ",
                line,
                flags=re.IGNORECASE,
            )

        # Strip HTML tags BEFORE bare URLs so href="https://..." does not swallow text;
        # require a tag letter after < or </ so math inequalities (x < 5 ... y > 3) survive
        line = re.sub(r"</?[a-zA-Z][^>]*>", " ", line)
        line = html.unescape(line)  # decode entities like 5&nbsp;km -> 5 km

        # Replace [https://... label] -> label, then remove bare [https://...] and raw URLs
        line = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", line)
        line = re.sub(r"\[https?://[^\]]+\]", " ", line)
        line = re.sub(r"https?://\S+", " ", line)

        # Remove wiki bold/italic markers while preserving italic possessives (''The Times'''s)
        line = line.replace("'''''", "")
        line = re.sub(r"'''(?=s\b)", "'", line)
        line = line.replace("'''", "").replace("''", "")

        # Normalize punctuation and spaces before checking the minimum word threshold
        line = normalize_prose(line)
        if count_prose_words(line) >= min_words_per_line:
            clean_lines.append(line)

    return " ".join(clean_lines)


def extract_diff_features(before_text, after_text, clean_input=True, min_words_per_line=1):
    """Compute simple before-vs-after revision features for diff modeling and drift checks.

    Uses min_words_per_line=1 by default so short single-sentence revisions (e.g. WETBench
    or short live diff lines) are not dropped; pass min_words_per_line=8 to mirror
    pilot_diff.py's conservative per-line filter.
    """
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

    # Smoothed, capped length_ratio + symmetric log_length_ratio so pure additions
    # (before_words == 0) never produce unbounded numeric outliers in linear models
    if before_words == 0 and after_words == 0:
        length_ratio = 1.0
    else:
        raw_ratio = (after_words + 1) / (before_words + 1)
        length_ratio = round(min(raw_ratio, 10.0), 4)
    log_length_ratio = round(math.log1p(after_words) - math.log1p(before_words), 4)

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
        "log_length_ratio": log_length_ratio,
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


def extract_added_removed_text(before_clean, after_clean):
    """Return (added_words_str, removed_words_str) for the words that actually changed in a diff."""
    before_tokens = WORD_RE.findall((before_clean or "").casefold())
    after_tokens = WORD_RE.findall((after_clean or "").casefold())
    matcher = difflib.SequenceMatcher(None, before_tokens, after_tokens, autojunk=True)

    added = []
    removed = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "equal":
            removed.extend(before_tokens[i1:i2])
            added.extend(after_tokens[j1:j2])

    return " ".join(added), " ".join(removed)
