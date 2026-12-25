"""Add revision scores to a separate dashboard snapshot of Spark output."""

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from scorer import load_diff_detector

ROOT = Path(__file__).resolve().parent
SCORES = Path("scored_edits/scores.jsonl")
WINDOWS = Path("window_metrics/latest_score_windows.json")
DRIFT = Path("window_metrics/latest_drift.json")
BATCHES = Path("batch_metrics.jsonl")
PASSTHROUGH = (
    "stage_counts.jsonl", "scored_edits/failed_revisions.jsonl",
    "window_metrics/latest_windows.json", "window_metrics/latest_sliding.json",
    "window_metrics/latest_sessions.json",
)


def read(path, default):
    if not path.exists():
        return default
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data)
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False, encoding="utf-8", mode="w") as temp:
        temp.write(text)
    os.replace(temp.name, path)


def score(row, model, version, threshold, cache):
    before = row.get("before_clean_text") or ""
    after = row.get("after_clean_text") or ""
    key = (before, after)
    if key not in cache:
        result = dict(diff_model_version=version, diff_threshold=threshold, diff_score=None,
                      diff_high_score=None, diff_explanation=None, diff_skip_reason=None)
        if not before.strip() or not after.strip():
            result["diff_skip_reason"] = "missing_before_or_after_prose"
        elif before == after:
            result["diff_skip_reason"] = "unchanged_prose"
        else:
            value = round(model.predict_score(before, after, clean_input=False), 3)
            result.update(diff_score=value, diff_high_score=value >= threshold,
                          diff_explanation=model.explain(before, after, clean_input=False))
        cache[key] = result
    return {**row, **cache[key]}


def windows(rows, original, version, threshold):
    base = [w for w in original if "avg_diff_score" not in w]
    statuses = {w["window"]["start"]: w["status"] for w in base}
    groups = defaultdict(list)
    for row in rows:
        if not row.get("event_ts"):
            continue
        dt = datetime.fromisoformat(row["event_ts"].replace("Z", "+00:00")).astimezone(timezone.utc)
        start = dt.replace(minute=dt.minute // 5 * 5, second=0, microsecond=0)
        groups[start, row.get("bot"), row.get("size_band")].append(row)
    for (start, bot, band), group in groups.items():
        begin = start.strftime("%Y-%m-%dT%H:%M:%SZ")
        end = (start + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        values = [r["diff_score"] for r in group if r["diff_score"] is not None]
        high = sum(r["diff_high_score"] is True for r in group)
        delays = [r["end_to_end_delay"] for r in group if r.get("end_to_end_delay") is not None]
        base.append(dict(window=dict(start=begin, end=end), bot=bot, size_band=band,
                         model_version=version, threshold=threshold, prose_count=len(group),
                         deletion_only_count=sum(bool(r.get("deletion_only")) for r in group),
                         scored_count=len(values), high_score_count=high,
                         high_score_share=round(high / len(values), 3) if values else None,
                         avg_diff_score=round(sum(values) / len(values), 3) if values else None,
                         avg_delay_sec=round(sum(delays) / len(delays), 2) if delays else None,
                         status=statuses.get(begin, "provisional")))
    return base


def drift(rows, version, threshold, metadata):
    baseline = metadata["drift_baseline"]
    human = baseline["wetbench_test_human_scores"]["mean"]
    ai = baseline["wetbench_test_ai_scores"]["mean"]
    scored = [r for r in rows if r["diff_score"] is not None]
    count = len(scored)
    mean = round(sum(r["diff_score"] for r in scored) / count, 4) if count else None
    flagged = [r for r in scored if r["diff_high_score"]]
    bots = sorted((r for r in flagged if r.get("bot") is True), key=lambda r: -r["diff_score"])
    return dict(model_version=version, threshold=threshold, reference_dataset="WETBench",
                updated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                live_scored_count=count, live_mean_score=mean,
                live_high_score_share=round(len(flagged) / count, 4) if count else None,
                baseline_human_mean_score=human, baseline_ai_mean_score=ai,
                score_shift_vs_baseline_human=round(mean - human, 4) if count else None,
                score_shift_alert=count >= 5 and mean > ai,
                high_scoring_bot_anomaly_count=len(bots),
                high_scoring_bot_anomalies=[{key: r.get(key) for key in ("title", "user", "comment", "event_ts",
                                            "new_revision", "size_band", "diff_score", "diff_explanation")}
                                            | {"after_clean_preview": (r.get("after_clean_text") or "")[:280]}
                                            for r in bots[:10]])


def refresh(source, target, detector, cache):
    model, version, threshold, metadata = detector
    rows = [score(row, model, version, threshold, cache) for row in read(source / SCORES, [])]
    summaries = windows(rows, read(source / WINDOWS, []), version, threshold)
    report = read(source / DRIFT, {})
    report["track_b"] = drift(rows, version, threshold, metadata)
    batches = read(source / BATCHES, [])
    for batch in batches:
        path = source / SCORES.parent / f"batch_{batch['batch_id']}.jsonl"
        if path.exists():
            records = [score(row, model, version, threshold, cache) for row in read(path, [])]
            batch.update(diff_model_version=version, diff_threshold=threshold,
                         diff_scored=sum(r["diff_score"] is not None for r in records),
                         diff_high_score=sum(r["diff_high_score"] is True for r in records))
    for name in PASSTHROUGH:
        path = source / name
        if path.exists():
            write(target / name, read(path, []))
    write(target / BATCHES, batches)
    write(target / WINDOWS, summaries)
    write(target / DRIFT, report)
    write(target / SCORES, rows)
    return report["track_b"]["live_scored_count"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Spark output directory")
    parser.add_argument("--watch", action="store_true", help="Refresh as Spark publishes new files")
    args = parser.parse_args()
    source = args.source.resolve()
    target = (ROOT / "output" / source.name).resolve()
    if not target.is_relative_to(ROOT / "output") or target.is_relative_to(source) or source.is_relative_to(target):
        parser.error("Choose a separate Spark output directory outside ml/output")
    detector = load_diff_detector()
    if detector[0] is None:
        parser.error("Missing ml/diff_detector_portable.json.gz")
    if not args.watch and not (source / SCORES).is_file():
        parser.error(f"Missing {source / SCORES}")
    cache = {}
    previous = None
    print(f"Dashboard output: {target}", flush=True)
    while True:
        files = [source / name for name in (*PASSTHROUGH, SCORES, WINDOWS, DRIFT, BATCHES)]
        files.extend(sorted((source / SCORES.parent).glob("batch_*.jsonl")))
        current = [(p, p.stat().st_mtime_ns) for p in files if p.exists()]
        if current != previous:
            count = refresh(source, target, detector, cache)
            print(f"{detector[1]}: {count} scored revisions", flush=True)
            previous = current
        if not args.watch:
            break
        time.sleep(3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
