# Spark Structured Streaming Part

This is my part of the project (*The Edit Between*): reading Marta's raw Wikimedia events and pre-fetched revision diffs from Kafka with Spark Structured Streaming, cleaning and deduplicating the stream, computing event-time windows, and saving idempotent scored edits and metrics for the dashboard.

## What Spark does here

Wikimedia's live stream sends around 25-30 events per second across all languages, talk pages, logs, and categories, and it does not include the actual text of each edit.

In `spark_streaming.py`, Spark pins `spark.sql.session.timeZone = "UTC"` and reads directly from Marta's Kafka topics (`kafka/README.md`) — `wiki.recentchange.raw.v1` for raw events and `wiki.recentchange.revisions.v1` for pre-fetched diffs — with `maxOffsetsPerTrigger` (default `5000`) for backpressure, so Spark never calls the MediaWiki API a second time:

1. **Filters, cleans, and separates true DLQ from normal traffic:** Reads `wiki.recentchange.raw.v1`, uses positive Unix `timestamp` seconds as event time (falling back to `meta.dt`), normalizes article titles (`_` -> space, collapses spaces, falls back to `event_id` if blank), and keeps only `en.wikipedia.org` article edits (`type == "edit"`, `namespace == 0`) with two distinct positive revision IDs. A missing `bot` flag stays `null` (kept distinct from `false`). Every batch's stage counts (`received`, `valid_enwiki_edits`, `filtered_non_enwiki`, `invalid_json`, `missing_server_name`, `bad_timestamp_or_revision`) are written to `output/stage_counts.jsonl`, while only genuinely malformed/broken records go to `output/invalid_events/`.
2. **Handles event time and duplicates:** Uses a **2-minute watermark** and bounded deduplication (`dropDuplicatesWithinWatermark`) on raw events — by `meta.id`, falling back to `server_name:id`, then `sha2(raw_value, 256)` (matching `kafka/pipeline.py`). On pre-fetched revisions, uses a wider **15-minute watermark** (`REVISIONS_WATERMARK_MINUTES`) so MediaWiki 120-second rate-limit backoffs never drop delayed diffs, deduplicating by `(event_id, new_revision)`.
3. **Scores pre-fetched diffs with real on-disk idempotency:** Reads `wiki.recentchange.revisions.v1`, normalizes titles here too, keeps full 1,600-character `before_text`/`after_text` excerpts, marks pure deletions (`after == ""`) with `deletion_only = true` and `ai_score = null`, tracks overall `diff_success` and `prose_yield` plus per-group (`bot` vs `human`) `diff_success` and `high_score_share`, and computes `end_to_end_delay` on live events (left `null` on replay fixtures). Scored edits are upserted by `score_key` (`server_name:new_revision:model_version`) into `output/scored_edits/scores.jsonl`, failed diff retrievals go to `output/scored_edits/failed_revisions.jsonl`, and `output/batch_metrics.jsonl` is upserted by `batch_id`. Right now `ai_score` uses a placeholder (`fallback-v0`) and configurable `AI_THRESHOLD` (default `0.5`) until we plug in the trained ML model (`ml/ai_detector.joblib`).
4. **Event-time windows (merged across batches + atomic writes):**
   - **5-minute tumbling windows** (`update` mode) by `bot` flag: total edits, edits whose comment mentions `"translat"`, and average byte change.
   - **2-minute session windows** (`append` mode) per normalized article `title`: catches repeat-edit bursts (`edit_count >= 2`) and separates `bot_edits`, `human_edits`, and `unknown_bot_edits`.
   - **10-minute sliding windows** (2-minute slide, `update` mode) by `bot` flag for smoother moving edit trends.
   - **5-minute event-time score windows** (`latest_score_windows.json`) grouped by `(window, bot, size_band, model_version)` reconciled directly from `scores.jsonl` (`prose_count`, `scored_count`, `deletion_only_count`, `high_score_share`, `avg_ai_score`, `avg_delay_sec`).
   - All window JSON/JSONL files are merged across micro-batches, preserve `null` keys, use UTC `...Z` timestamps, write atomically via `.tmp` + `os.replace()`, and tag buckets as `"provisional"` vs `"closed"` using each stream's real watermark (`max_event_ts - 2 min` for raw edit windows, `max_event_ts - 15 min` for revision score windows).

## Files in `spark/`

- `spark_schema.py` — explicit Spark schemas for both Kafka topics (`EVENT_SCHEMA` for raw events and `REVISION_SCHEMA` for pre-fetched revision diffs).
- `spark_streaming.py` — main Spark Structured Streaming job (automatically selects the Kafka connector jar matching PySpark 3.5.x or 4.x).
- `requirements.txt` — Python dependencies needed to run Spark and the test scripts on the host (`pyspark`, `kafka-python`).
- `test_spark_pipeline.py` — offline unit test script (15 tests, no Docker or Kafka needed) checking filtering, title cleanup, deduplication, SQL null/timestamp-overflow/`sha2` edge cases, all 3 windows, multi-batch sink merging, idempotency, stage counts vs DLQ, 15-min score window closure, `model_version` separation, and pure deletions.
- `test_streaming_recovery.py` — real offline Structured Streaming test (3 tests, no Docker or Kafka needed) using `readStream` + `availableNow=True` to verify raw watermark late-event dropping, cross-batch deduplication, session-window closing, checkpoint stop/restart recovery, and 5-min-late revision survival inside the 15-min revision watermark.
- `test_kafka_integration.py` — integration test (4 checks) verifying the 4 Docker Kafka topics and reading/cleaning the replay fixture with Spark.
- `test_late_events.py` — live Kafka test producer that sends malformed JSON, non-English edits, duplicates, a session burst `[T, T+2m30s)`, late events (1 min inside vs 5 min outside the 2-minute watermark), and `+5 min` / follow-up nudges to close the session window.

Shared files at the repository root used by Spark:
- `../docker-compose.yml` — unified Compose file for Kafka (`127.0.0.1:19092` / `kafka:29092`), topics, workers (`--profile live`), and an optional containerized Spark standalone cluster (`--profile spark-cluster`, bound to `127.0.0.1:8080` / `127.0.0.1:7077`).
- `../.gitignore` — ignores `checkpoints/`, `output/`, and `__pycache__/`.

## What gets saved in `output/`

When `spark_streaming.py` runs, it writes under `OUTPUT_BASE` (default `output/`):
- `output/stage_counts.jsonl` — per-batch reconciliation counts (`received`, `valid_enwiki_edits`, `filtered_non_enwiki`, `invalid_total`).
- `output/invalid_events/invalid_batch_<id>.jsonl` — genuinely malformed or broken records only (normal filtered traffic is counted in `stage_counts.jsonl` instead).
- `output/scored_edits/scores.jsonl` — deduplicated master file of usable prose diffs upserted by `score_key` (with full 1,600-char `before_text`/`after_text`, normalized `title`, `bot`, `size_band`, `deletion_only`, `ai_score`, `high_score`, `threshold`, `end_to_end_delay`).
- `output/scored_edits/failed_revisions.jsonl` — failed MediaWiki diff retrievals for dashboard inspection.
- `output/batch_metrics.jsonl` — per-batch retrieval and scoring stats upserted by `batch_id` (`diff_success`, `prose_yield`, plus bot vs human breakdown and `high_score_share`).
- `output/window_metrics/latest_windows.json` — merged 5-minute tumbling windows by `bot` flag (`provisional` vs `closed`).
- `output/window_metrics/latest_sessions.json` — accumulated closed repeat-edit bursts (`edit_count >= 2`) from the 2-minute session windows.
- `output/window_metrics/latest_sliding.json` — merged 10-minute sliding windows (2-minute slide, `provisional` vs `closed`).
- `output/window_metrics/latest_score_windows.json` — 5-minute event-time score summaries grouped by `bot`, `size_band`, and `model_version`.

## How to run it

Install the host Python dependencies once (from the repository root):
```bash
python3 -m pip install -r spark/requirements.txt
```

### Live stream

From the repository root, start Kafka and the live Wikimedia workers:
```bash
docker compose --profile live up --build -d
```

Run Spark locally on the host against the live Kafka topics (`127.0.0.1:19092`):
```bash
CHECKPOINT_DIR=checkpoints/live OUTPUT_BASE=output/live python3 spark/spark_streaming.py
```

*(To start completely fresh instead of resuming from the saved checkpoint, delete `checkpoints/live` and `output/live` first. Restarting without deleting checkpoints resumes cleanly from saved Kafka offsets.)*

Or run with `spark-submit` (pass the Kafka connector package matching your local Spark version — e.g. `2.13:4.1.1` for Spark 4.1.1, or `2.12:3.5.3` for Spark 3.5.3):
```bash
CHECKPOINT_DIR=checkpoints/live OUTPUT_BASE=output/live \
spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1 spark/spark_streaming.py
```

### Offline replay fixture

To test without hitting Wikimedia, start Kafka, create the topics, and load Marta's 6-event replay fixture:
```bash
docker compose up -d --wait kafka
docker compose run --rm --no-deps topics
docker compose run --rm --no-deps --build producer replay
```

*(If you also want the optional Docker Spark Master + Worker UI on `http://127.0.0.1:8080`, start them with `docker compose --profile spark-cluster up -d`.)*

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

1. **Offline unit tests (15 checks, no Docker or Kafka required):**
```bash
python3 spark/test_spark_pipeline.py
```

2. **Real Structured Streaming watermark & checkpoint recovery tests (3 checks, no Docker or Kafka required):**
```bash
python3 spark/test_streaming_recovery.py
```

3. **Kafka + Spark integration test (4 checks, requires Docker Kafka + replay fixture loaded):**
```bash
python3 spark/test_kafka_integration.py
```

4. **Live late-events, watermark, and session-burst producer:**
Start `spark/spark_streaming.py` on the replay topic in one terminal, then run in a second terminal:
```bash
python3 spark/test_late_events.py
```
