import argparse
import difflib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

STREAM = "https://stream.wikimedia.org/v2/stream/recentchange"
COMPARE = "https://en.wikipedia.org/w/api.php"
GROUPS = ("bot_marked", "unflagged")
BANDS = ("8–24", "25–74", "75+")
WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*", re.UNICODE)


class DiffCells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.lines = {"diff-deletedline": [], "diff-addedline": []}
        self.side = None
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "td":
            classes = (dict(attrs).get("class") or "").split()
            self.side = next((name for name in classes if name in self.lines), None)
            self.parts = []

    def handle_data(self, data):
        if self.side:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.side:
            self.lines[self.side].append("".join(self.parts))
            self.side = None


def prose_lines(lines):
    text = "\n".join(lines)
    text = re.sub(r"<!--.*?(?:-->|\Z)", " ", text, flags=re.S)
    text = re.sub(r"<ref\b[^>]*/>", " ", text, flags=re.I)
    text = re.sub(r"<ref\b[^>]*>.*?(?:</ref\s*>|\Z)", " ", text, flags=re.I | re.S)
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("=", "|", "!", "{", "}", "*", "#", ";", ":")):
            continue
        if "[[" in line and re.search(r"\[\[\s*(Category|File|Image):", line, re.I):
            continue
        raw = line
        line = re.sub(r"\{\{[^{}]*\}\}", " ", line)
        if any(marker in line.casefold() for marker in ("{{", "}}", "<ref", "</ref", "<!--", "-->")):
            continue
        line = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]|]+)\]\]", r"\1", line)
        line = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", line)
        line = re.sub(r"</?[a-zA-Z][^>]*>", " ", line)
        line = re.sub(r"https?://\S+", " ", line)
        tokens = WORD.findall(line.casefold())
        if len(tokens) >= 8:
            yield raw, " ".join(line.split()), tokens


def prose_words(lines):
    return [word for _, _, tokens in prose_lines(lines) for word in tokens]


def excerpt(lines):
    raw = "\n".join(lines)
    if len(raw) <= 1600:
        return raw
    candidates = list(prose_lines(lines))
    if not candidates:
        return raw[:1600]
    selected = "\n".join(line for line, _, _ in candidates)
    if len(selected) <= 1600:
        return selected
    return "\n".join(clean for _, clean, _ in candidates)[:1600]


def classify(body, *, include_excerpts=False):
    diff = DiffCells()
    diff.feed(body)
    before = prose_words(diff.lines["diff-deletedline"])
    after = prose_words(diff.lines["diff-addedline"])
    matcher = difflib.SequenceMatcher(None, before, after, autojunk=True)
    removed = added = 0
    for operation, first, last, start, end in matcher.get_opcodes():
        if operation != "equal":
            removed += last - first
            added += end - start
    size = max(removed, added)
    band = None
    if size >= 8:
        band = BANDS[0] if size < 25 else BANDS[1] if size < 75 else BANDS[2]
    result = {"removed_words": removed, "added_words": added, "size_band": band}
    if include_excerpts:
        result["before"] = excerpt(diff.lines["diff-deletedline"])
        result["after"] = excerpt(diff.lines["diff-addedline"])
    return result


def capture(args, headers):
    deadline = time.monotonic() + args.seconds
    rng = random.Random(args.seed)
    samples = {group: [] for group in GROUPS}
    eligible = Counter()
    seen = set()
    error = None
    try:
        request = Request(STREAM, headers={**headers, "Accept": "text/event-stream"})
        with urlopen(request, timeout=min(10, args.seconds)) as stream:
            for raw in stream:
                if time.monotonic() >= deadline:
                    break
                if not raw.startswith(b"data:"):
                    continue
                try:
                    event = json.loads(raw[5:])
                except ValueError:
                    continue
                if (
                    not isinstance(event, dict)
                    or event.get("server_name") != "en.wikipedia.org"
                    or event.get("namespace") != 0
                    or event.get("type") != "edit"
                    or type(event.get("bot")) is not bool
                ):
                    continue
                revision = event.get("revision")
                if not isinstance(revision, dict):
                    continue
                old, new = revision.get("old"), revision.get("new")
                if any(type(value) is not int or value < 1 for value in (old, new)) or old == new or new in seen:
                    continue
                seen.add(new)
                group = GROUPS[0] if event["bot"] else GROUPS[1]
                eligible[group] += 1
                entry = {"old_revision": old, "new_revision": new}
                if len(samples[group]) < args.per_group:
                    samples[group].append(entry)
                else:
                    index = rng.randrange(eligible[group])
                    if index < args.per_group:
                        samples[group][index] = entry
            else:
                error = "Stream closed before the capture deadline"
    except (OSError, URLError) as exc:
        error = str(exc)
    return samples, eligible, error


def enrich(entry, headers, *, include_excerpts=False):
    parameters = urlencode(
        dict(action="compare", fromrev=entry["old_revision"], torev=entry["new_revision"],
             prop="diff", difftype="table", format="json", formatversion=2, maxlag=5)
    )
    request = Request(f"{COMPARE}?{parameters}", headers=headers)
    try:
        with urlopen(request, timeout=10) as response:
            data = response.read(500_001)
            if len(data) > 500_000:
                return {**entry, "status": "failed", "error": "Diff response exceeds 500 KB"}, False
            payload = json.loads(data)
    except HTTPError as exc:
        backoff = exc.code in (429, 503)
        result = {**entry, "status": "failed", "error": f"HTTP {exc.code}"}
        if backoff and exc.headers:
            result["retry_after_seconds"] = max(120, retry_after_seconds(exc.headers.get("Retry-After", ""), 120))
        return result, backoff
    except (OSError, HTTPException, ValueError, RecursionError) as exc:
        return {**entry, "status": "failed", "error": str(exc)}, False
    if not isinstance(payload, dict):
        return {**entry, "status": "failed", "error": "Invalid MediaWiki response"}, False
    if "error" in payload:
        error = payload["error"]
        code = error.get("code") if isinstance(error, dict) else None
        code = code if isinstance(code, str) and code else "unknown"
        return {**entry, "status": "failed", "error": code}, code in ("maxlag", "ratelimited")
    comparison = payload.get("compare")
    body = comparison.get("body") if isinstance(comparison, dict) else None
    if not isinstance(body, str):
        return {**entry, "status": "failed", "error": "Missing diff body"}, False
    if body and not re.search(r"diff-(?:addedline|deletedline)", body):
        return {**entry, "status": "failed", "error": "Unrecognized diff HTML"}, False
    try:
        result = classify(body, include_excerpts=include_excerpts)
    except (ValueError, AssertionError) as exc:
        return {**entry, "status": "failed", "error": f"Invalid diff HTML: {exc}"}, False
    return {**entry, "status": "fetched", **result}, False


def retry_after_seconds(value, default=30):
    try:
        if value.isdigit():
            return int(value)
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(0, math.ceil((deadline - datetime.now(timezone.utc)).total_seconds()))
    except (TypeError, ValueError, OverflowError):
        return default


def percent(numerator, denominator):
    return round(100 * numerator / denominator, 1) if denominator else None


def summarize(eligible, records):
    result = {}
    for group in GROUPS:
        rows = records[group]
        attempted = sum(row["status"] != "skipped" for row in rows)
        fetched = sum(row["status"] == "fetched" for row in rows)
        bands = Counter(row.get("size_band") for row in rows)
        prose = sum(bands[band] for band in BANDS)
        result[group] = {
            "eligible": eligible[group],
            "sampled": len(rows),
            "attempted": attempted,
            "fetched": fetched,
            "failed": attempted - fetched,
            "skipped": len(rows) - attempted,
            "prose_candidates": prose,
            "diff_success_pct": percent(fetched, attempted),
            "prose_yield_pct": percent(prose, fetched),
            "size_bands": {band: bands[band] for band in BANDS},
        }
    pairs = {band: min(result[group]["size_bands"][band] for group in GROUPS) for band in BANDS}
    return result, pairs


def main():
    parser = argparse.ArgumentParser(description="Sample Wikipedia revisions and estimate comparable prose edits.")
    parser.add_argument("--contact", required=True, help="Email or public project URL for Wikimedia requests")
    parser.add_argument("--seconds", type=int, default=1800, help="Length of live capture")
    parser.add_argument("--per-group", type=int, default=120, help="Maximum sampled revisions per bot-flag group")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--output", type=Path, default=Path("pilot_results.json"))
    args = parser.parse_args()
    if args.seconds < 1 or args.per_group < 1 or any(char in args.contact for char in "\r\n"):
        parser.error("Use positive limits and a single-line contact")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output path.")
    headers = {"User-Agent": f"TheEditBetweenPilot/1.0 ({args.contact})"}
    print(f"Capturing for up to {args.seconds} seconds before fetching diffs.", file=sys.stderr, flush=True)
    samples, eligible, capture_error = capture(args, headers)
    print(f"Eligible events: {dict(eligible)}. Fetching sampled diffs.", file=sys.stderr, flush=True)
    records = {group: [] for group in GROUPS}
    pending = [(group, samples[group][index]) for index in range(max(map(len, samples.values())))
               for group in GROUPS if index < len(samples[group])]
    stopped = False
    for group, entry in pending:
        if stopped:
            records[group].append({**entry, "status": "skipped", "error": "API asked the pilot to back off"})
            continue
        record, stopped = enrich(entry, headers)
        records[group].append(record)
        time.sleep(1)
    groups, pairs = summarize(eligible, records)
    report = {
        "capture_seconds_requested": args.seconds,
        "capture_error": capture_error,
        "api_backoff": stopped,
        "sample_limit_per_group": args.per_group,
        "seed": args.seed,
        "groups": groups,
        "comparable_pairs_by_size": pairs,
        "comparable_pairs_total": sum(pairs.values()),
        "records": records,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, ensure_ascii=False, indent=2))
    return int(bool(capture_error or stopped or not pending or not sum(group["fetched"] for group in groups.values())))


if __name__ == "__main__":
    sys.exit(main())
