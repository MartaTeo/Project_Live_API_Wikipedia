# Spark Structured Streaming Part

This is my part of the project (*The Edit Between*): reading Marta's raw Wikimedia events and pre-fetched revision diffs from Kafka with Spark Structured Streaming, cleaning and deduplicating the stream, computing event-time windows, and saving scored edits and metrics for the dashboard.

## What Spark does here

Wikimedia's live stream sends around 25-30 events per second across all languages, talk pages, logs, and categories, and it does not include the actual text of each edit.

In `spark_streaming.py`, Spark reads directly from Marta's Kafka topics (`kafka/README.md`) — `wiki.recentchange.raw.v1` for raw events and `wiki.recentchange.revisions.v1` for pre-fetched diffs — so Spark does not call the MediaWiki API a second time:

1. **Filters and cleans English Wikipedia article edits:** Reads `wiki.recentchange.raw.v1`, uses the JSON `timestamp` (Unix seconds) as event time (falling back to `meta.dt`), normalizes article titles (`_` -> space, collapses extra spaces, falls back to `event_id` if blank), and keeps only `en.wikipedia.org` edits with `type == "edit"`, `namespace == 0`, and two distinct positive revision IDs. A missing `bot` flag stays `null` (kept distinct from `false`). Rejected or non-article events are saved to `output/invalid_events/` with the reason.
2. **Handles event time and duplicates:** Uses a **2-minute watermark** and bounded deduplication (`dropDuplicatesWithinWatermark`) — by `meta.id` (falling back to `server_name:id`, matching `kafka/pipeline.py`) on raw events, and by `(event_id, new_revision)` on revision diffs.
3. **Scores pre-fetched diffs and tracks retrieval health:** Reads `wiki.recentchange.revisions.v1`, normalizes titles here as well, computes overall and per-group (`bot` vs `human`) `diff_success`, `prose_yield`, and `high_score_share`, attaches an idempotent `score_key` (`server_name:new_revision:model_version`), and computes `end_to_end_delay` on live events (left `null` on replay fixtures). Right now `ai_score` uses a simple placeholder (`fallback-v0`) until we plug in the trained ML model (`model/ai_detector.joblib`).
4. **Three event-time windows:**
   - **5-minute tumbling windows** (`update` mode) by `bot` flag: counts total edits, edits whose comment mentions `"translat"`, and average byte change.
   - **2-minute session windows** (`append` mode) per normalized article `title`: catches repeat-edit bursts (`edit_count >= 2`) and separates `bot_edits`, `human_edits`, and `unknown_bot_edits`.
   - **10-minute sliding windows** (2-minute slide, `update` mode) by `bot` flag for smoother moving edit trends.

## Files in `spark/`

- `spark_schema.py` — explicit Spark schemas for both Kafka topics (`EVENT_SCHEMA` for raw events and `REVISION_SCHEMA` for pre-fetched revision diffs).
- `spark_streaming.py` — main Spark Structured Streaming job (automatically selects the Kafka connector jar matching PySpark 3.5.x or 4.x).
- `test_spark_pipeline.py` — offline test script (8 tests, no Docker or Kafka needed) checking filtering, title cleanup, deduplication, missing flags, all 3 windows, and revision scoring.
- `test_kafka_integration.py` — integration test (4 checks) verifying the 4 Docker Kafka topics and reading/cleaning the replay fixture with Spark.
- `test_late_events.py` — test producer that sends malformed JSON, non-English edits, duplicates, a session burst, and late events (1 min inside vs 5 min outside the 2-minute watermark).

Shared files at the repository root used by Spark:
- `../docker-compose.yml` — unified Compose file for Kafka (`127.0.0.1:19092` / `kafka:29092`), topics, workers, and Spark (`8080` UI / `7077` master).
- `../.gitignore` — ignores `checkpoints/`, `output/`, and `__pycache__/`.

## What gets saved in `output/`

When `spark_streaming.py` runs, it writes under `OUTPUT_BASE` (default `output/`):
- `output/invalid_events/invalid_batch_<id>.jsonl` — skipped/non-article events and why they were excluded.
- `output/scored_edits/batch_<id>.jsonl` — usable prose diffs with `score_key`, `before_text`, `after_text`, normalized `title`, `bot`, `removed_words`, `added_words`, `size_band`, `ai_score`, `high_score`, and `end_to_end_delay`.
- `output/batch_metrics.jsonl` — per-batch retrieval and scoring stats (`diff_success`, `prose_yield`, plus bot vs human breakdown and `high_score_share`).
- `output/window_metrics/latest_windows.json` — latest 5-minute tumbling window table by `bot` flag (for the Streamlit dashboard).
- `output/window_metrics/latest_sessions.json` — repeat-edit bursts (`edit_count >= 2`) from the 2-minute session windows.
- `output/window_metrics/latest_sliding.json` — latest 10-minute sliding window rows (2-minute slide).

## How to run it

### Live stream

From the repository root, start Kafka, the live Wikimedia workers, and Spark:
```bash
docker compose --profile live up --build -d
```

Run Spark against the live Kafka topics (`127.0.0.1:19092`):
```bash
rm -rf checkpoints/live output/live
CHECKPOINT_DIR=checkpoints/live OUTPUT_BASE=output/live python3 spark/spark_streaming.py
```

Or run with `spark-submit` (pass the Kafka connector package matching your Spark version — e.g. `2.13:4.1.1` for Spark 4.1.1, or `2.12:3.5.3` for Spark 3.5.3):
```bash
CHECKPOINT_DIR=checkpoints/live OUTPUT_BASE=output/live \
spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1 spark/spark_streaming.py
```

### Offline replay fixture

To test without hitting Wikimedia, start Kafka + Spark, create the topics, and load Marta's 6-event replay fixture:
```bash
docker compose up -d --wait kafka spark
docker compose run --rm --no-deps topics
docker compose run --rm --no-deps --build producer replay
```

Then run Spark on the replay topics with a separate checkpoint and output folder:
```bash
rm -rf checkpoints/replay output/replay
CHECKPOINT_DIR=checkpoints/replay \
OUTPUT_BASE=output/replay \
RAW_TOPIC=wiki.replay.raw.v1 \
REVISIONS_TOPIC=wiki.replay.revisions.v1 \
STARTING_OFFSETS=earliest \
python3 spark/spark_streaming.py
```

Press `Ctrl+C` to stop Spark cleanly.

## How to run the tests

1. **Offline Spark tests (no Docker or Kafka required):**
```bash
python3 spark/test_spark_pipeline.py
```

2. **Kafka + Spark integration test (requires Docker Kafka + replay fixture loaded):**
```bash
python3 spark/test_kafka_integration.py
```

3. **Late events, watermark, and session-burst test:**
Start `spark/spark_streaming.py` on the replay topic in one terminal, then run in a second terminal:
```bash
python3 spark/test_late_events.py
```
