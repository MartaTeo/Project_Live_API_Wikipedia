# Spark Structured Streaming Part

This is my part of the project (*The Edit Between*): reading the raw Wikipedia events from Kafka with Spark, cleaning them, fetching the actual text changes, and grouping everything into 5-minute windows.

## What Spark does here

Wikimedia's live stream sends around 25-30 events per second (all languages, talk pages, logs, categories, etc.), and it doesn't include the actual text of the edit — only metadata and revision IDs.

In `spark_streaming.py`, Spark does four main things:

1. **Filters valid English article edits (DLQ):** Only keeps `en.wikipedia.org` edits with `type == "edit"` and `namespace == 0` that have a valid timestamp and `old`/`new` revision IDs. Anything broken or not an English article edit goes to the `wikimedia-invalid` topic with a short error message.
2. **Handles event time & duplicates:** Parses `meta.dt` as the timestamp, uses a **2-minute watermark** for late events, and drops duplicate revisions (`server_name`, `rev_new`).
3. **Fetches diffs from Wikipedia:** Every 10 seconds, grabs up to 5 edits per batch and calls the MediaWiki Compare API to get `before_text` and `after_text`. I added a small `0.4s` pause and a `User-Agent` header so Wikipedia doesn't block us with HTTP 429 errors. If the added text has at least 5 words, it saves the edit to `output/scored_edits/` with an `ai_score` (right now a simple placeholder until we add the trained ML model).
4. **Windows (tumbling, session, and sliding):**
   - **5-minute tumbling windows** by `bot` flag (`True` vs `False`), counting total edits, edits whose comment mentions `"translat"`, and average byte change.
   - **2-minute session windows** per article `title` (`append` mode) to catch repeat-edit bursts (and show `bot_edits` vs `human_edits` on the same page).
   - **10-minute sliding windows** (updated every 2 minutes) by `bot` flag for smoother moving edit trends.

## Files on this branch

- `docker-compose.yml` - starts ZooKeeper, Kafka (`localhost:9092`), and Spark (`8080` UI / `7077` master), same setup as the class labs.
- `spark_schema.py` - schema (`EVENT_SCHEMA`) for the Wikimedia JSON messages.
- `spark_streaming.py` - main Spark streaming job.
- `test_late_events.py` - small script to test invalid JSON (DLQ), duplicates, session bursts, and late events (inside vs outside the 2-min watermark).
- `.gitignore` - ignores `checkpoints/`, `output/`, and `__pycache__/`.

## What gets saved in `output/`

When `spark_streaming.py` runs, it writes:
- `output/scored_edits/batch_<id>.jsonl` - the sampled edits with before/after text, `bot`, `comment`, `is_translation`, `ai_score`, and `end_to_end_delay`.
- `output/batch_metrics.jsonl` - how many diffs we tried, fetched, and scored (`diff_success`, `prose_yield`) for each batch.
- `output/window_metrics/latest_windows.json` - latest 5-minute tumbling window table by `bot` flag (for the Streamlit dashboard).
- `output/window_metrics/latest_sessions.json` - repeat-edit bursts (`edit_count >= 2`) from the 2-minute session windows.
- `output/window_metrics/latest_sliding.json` - latest 10-minute sliding window rows (2-minute slide).

## How to run it

Start Docker Desktop, then:
```bash
docker compose up -d
docker compose ps
```

Create the topics if they don't exist yet:
```bash
docker exec kafka kafka-topics --create --if-not-exists --bootstrap-server kafka:29092 --topic wikimedia-raw --partitions 2 --replication-factor 1
docker exec kafka kafka-topics --create --if-not-exists --bootstrap-server kafka:29092 --topic wikimedia-invalid --partitions 1 --replication-factor 1
```

With the Kafka producer streaming into `wikimedia-raw`, run Spark:
```bash
rm -rf checkpoints output
python3 spark_streaming.py
```

If you want to run the edge-case test (malformed JSON, French edit, duplicate, session burst, and late events) instead of the live stream:
```bash
python3 test_late_events.py
```

If you want to check what got rejected and sent to the DLQ topic:
```bash
docker compose exec kafka kafka-console-consumer --bootstrap-server kafka:29092 --topic wikimedia-invalid --max-messages 5
```
