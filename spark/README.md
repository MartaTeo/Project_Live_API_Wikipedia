# Spark Structured Streaming Part

This is my part of the project (*The Edit Between*): reading the raw Wikipedia events from Kafka with Spark, cleaning them, fetching the actual text changes, and grouping everything into 5-minute windows.

## What Spark does here

Wikimedia's live stream sends around 25-30 events per second (all languages, talk pages, logs, categories, etc.), and it doesn't include the actual text of the edit — only metadata and revision IDs.

In `spark_streaming.py`, Spark reads directly from Marta's Kafka topics (`kafka/README.md`) — `wiki.recentchange.raw.v1` for raw events and `wiki.recentchange.revisions.v1` for pre-fetched diffs — so it does not call the MediaWiki API a second time:

1. **Filters valid English article edits:** Reads `wiki.recentchange.raw.v1`, uses the JSON `timestamp` (Unix seconds) as event time, normalizes titles (`_` -> space), and keeps only `en.wikipedia.org` edits with `type == "edit"` and `namespace == 0` that have `old`/`new` revision IDs. Rejected or non-article events are saved to `output/invalid_events/` with an error reason.
2. **Handles event time & duplicates:** Uses a **2-minute watermark** and drops duplicate raw events by `meta.id` (falling back to `server_name + "_" + id`), and duplicate revision diffs by `(event_id, new_revision)`.
3. **Scores pre-fetched diffs:** Reads `wiki.recentchange.revisions.v1`, computes `diff_success` (`status == "fetched"`) and `prose_yield` (`size_band IS NOT NULL`), and scores usable prose edits (`output/scored_edits/`). Right now `ai_score` is a simple placeholder until we add the trained ML model (`model/ai_detector.joblib`).
4. **Windows (tumbling, session, and sliding):**
   - **5-minute tumbling windows** by `bot` flag (`True` vs `False`), counting total edits, edits whose comment mentions `"translat"`, and average byte change.
   - **2-minute session windows** per normalized article `title` (`append` mode) to catch repeat-edit bursts (and show `bot_edits` vs `human_edits` on the same page).
   - **10-minute sliding windows** (updated every 2 minutes) by `bot` flag for smoother moving edit trends.

## Files on this branch

- `../docker-compose.yml` - single shared Compose file at the repo root for Kafka (`127.0.0.1:19092` / `kafka:29092`), topics, workers, and Spark (`8080` UI / `7077` master).
- `spark_schema.py` - schema (`EVENT_SCHEMA`) for the Wikimedia JSON messages.
- `spark_streaming.py` - main Spark streaming job.
- `test_late_events.py` - small script to test invalid JSON (DLQ), duplicates, session bursts, and late events (inside vs outside the 2-min watermark).
- `.gitignore` - ignores `checkpoints/`, `output/`, and `__pycache__/`.

## What gets saved in `output/`

When `spark_streaming.py` runs, it writes:
- `output/invalid_events/invalid_batch_<id>.jsonl` - rejected/non-article events and why they were skipped.
- `output/scored_edits/batch_<id>.jsonl` - sampled diffs from Marta's revisions topic with `before_text`, `after_text`, `bot`, `removed_words`, `added_words`, `size_band`, `ai_score`, and `end_to_end_delay`.
- `output/batch_metrics.jsonl` - how many diffs we tried, fetched, and scored (`diff_success`, `prose_yield`) for each batch.
- `output/window_metrics/latest_windows.json` - latest 5-minute tumbling window table by `bot` flag (for the Streamlit dashboard).
- `output/window_metrics/latest_sessions.json` - repeat-edit bursts (`edit_count >= 2`) from the 2-minute session windows.
- `output/window_metrics/latest_sliding.json` - latest 10-minute sliding window rows (2-minute slide).

## How to run it

From the repository root, start Kafka + the live Wikimedia workers + Spark using the shared `docker-compose.yml`:
```bash
docker compose --profile live up --build -d
```

Run Spark against the live Kafka topics (`127.0.0.1:19092`):
```bash
rm -rf checkpoints output
python3 spark/spark_streaming.py
```

Or test offline against the built-in replay fixture:
```bash
docker compose up -d --wait kafka spark
docker compose run --rm --no-deps topics
docker compose run --rm --no-deps --build producer replay

rm -rf checkpoints output
RAW_TOPIC=wiki.replay.raw.v1 REVISIONS_TOPIC=wiki.replay.revisions.v1 STARTING_OFFSETS=earliest python3 spark/spark_streaming.py
```

Check rejected/skipped events saved by Spark in `output/invalid_events/`.
