# Spark Structured Streaming Part

This is my part of the project (*The Edit Between*): reading the raw Wikipedia events from Kafka with Spark, cleaning them, fetching the actual text changes, and grouping everything into 5-minute windows.

## What Spark does here

Wikimedia's live stream sends around 25-30 events per second (all languages, talk pages, logs, categories, etc.), and it doesn't include the actual text of the edit — only metadata and revision IDs.

In `spark_streaming.py`, Spark does four main things:

1. **Filters valid English article edits (DLQ):** Only keeps `en.wikipedia.org` edits with `type == "edit"` and `namespace == 0` that have a valid timestamp and `old`/`new` revision IDs. Anything broken or not an English article edit goes to the `wikimedia-invalid` topic with a short error message.
2. **Handles event time & duplicates:** Parses `meta.dt` as the timestamp, uses a **2-minute watermark** for late events, and drops duplicate revisions (`server_name`, `rev_new`).
3. **Fetches diffs from Wikipedia:** Every 10 seconds, grabs up to 5 edits per batch and calls the MediaWiki Compare API to get `before_text` and `after_text`. I added a small `0.4s` pause and a `User-Agent` header so Wikipedia doesn't block us with HTTP 429 errors. If the added text has at least 5 words, it saves the edit to `output/scored_edits/` with an `ai_score` (right now a simple placeholder until we add the trained ML model).
4. **5-minute windows:** Groups valid edits into 5-minute tumbling windows by `bot` flag (`True` vs `False`), counting total edits, edits whose comment mentions `"translat"`, and the average byte change.

## Files on this branch

- `docker-compose.yml` - starts ZooKeeper, Kafka (`localhost:9092`), and Spark (`8080` UI / `7077` master), same setup as the class labs.
- `spark_schema.py` - schema (`EVENT_SCHEMA`) for the Wikimedia JSON messages.
- `spark_streaming.py` - main Spark streaming job.
- `.gitignore` - ignores `checkpoints/`, `output/`, and `__pycache__/`.

## What gets saved in `output/`

When `spark_streaming.py` runs, it writes:
- `output/scored_edits/batch_<id>.jsonl` - the sampled edits with before/after text, `bot`, `comment`, `is_translation`, `ai_score`, and `end_to_end_delay`.
- `output/batch_metrics.jsonl` - how many diffs we tried, fetched, and scored (`diff_success`, `prose_yield`) for each batch.
- `output/window_metrics/latest_windows.json` - latest 5-minute window table by `bot` flag (for the Streamlit dashboard).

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

If you want to check what got rejected and sent to the DLQ topic:
```bash
docker compose exec kafka kafka-console-consumer --bootstrap-server kafka:29092 --topic wikimedia-invalid --max-messages 5
```
