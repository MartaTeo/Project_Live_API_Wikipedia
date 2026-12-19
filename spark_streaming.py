import json
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg,
    coalesce,
    col,
    concat,
    count,
    from_json,
    lit,
    lower,
    regexp_replace,
    session_window,
    timestamp_seconds,
    trim,
    when,
    window,
)
from spark_schema import EVENT_SCHEMA, REVISION_SCHEMA

# Match Marta's Kafka handoff settings in kafka/README.md
# (can be overridden with env vars to test replay topics easily)
KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
RAW_TOPIC = os.getenv("RAW_TOPIC", "wiki.recentchange.raw.v1")
REVISIONS_TOPIC = os.getenv("REVISIONS_TOPIC", "wiki.recentchange.revisions.v1")
STARTING_OFFSETS = os.getenv("STARTING_OFFSETS", "latest")

MODEL_PATH = "model/ai_detector.joblib"
OUTPUT_DIR = "output/scored_edits"
INVALID_DIR = "output/invalid_events"
WINDOW_DIR = "output/window_metrics"
METRICS_FILE = "output/batch_metrics.jsonl"

# Load the trained ML model if it exists; otherwise use a simple placeholder score for now
model = None
model_version = "fallback-v0"
if os.path.exists(MODEL_PATH):
    import joblib
    model = joblib.load(MODEL_PATH)
    model_version = "tfidf-v1"


def predict_ai_score(text):
    if model is not None:
        prob = model.predict_proba([text])[0][1]
        return float(prob)

    # Simple placeholder score until the offline ML model is added
    word_count = len((text or "").split())
    score = 0.15 + 0.01 * min(word_count, 80)
    return round(min(0.95, score), 3)


def save_invalid(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    os.makedirs(INVALID_DIR, exist_ok=True)
    rows = batch_df.select("raw_value", "error").collect()

    out_path = os.path.join(INVALID_DIR, f"invalid_batch_{batch_id}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"raw_value": row["raw_value"], "error": row["error"]}, ensure_ascii=False) + "\n")

    print(f"Invalid/skipped events (batch {batch_id}): saved {len(rows)} rows -> {out_path}")


def score_revisions(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = batch_df.collect()

    attempted = len(rows)
    fetched = 0
    results = []

    for row in rows:
        if row["status"] == "fetched":
            fetched += 1
        else:
            continue

        # Only score diffs that Marta's worker marked as usable prose (size_band is not None)
        if row["size_band"] is None:
            continue

        after_txt = row["after"] or ""
        before_txt = row["before"] or ""
        score = predict_ai_score(after_txt)

        if row["event_ts"] is not None:
            event_time_str = row["event_ts"].isoformat()
            delay_sec = round(time.time() - row["event_ts"].timestamp(), 2)
        else:
            event_time_str = None
            delay_sec = None

        record = {
            "event_id": row["event_id"],
            "source": row["source"],
            "event_ts": event_time_str,
            "title": row["title"],
            "old_revision": row["old_revision"],
            "new_revision": row["new_revision"],
            "bot": row["bot"],
            "removed_words": row["removed_words"],
            "added_words": row["added_words"],
            "size_band": row["size_band"],
            "before_text": before_txt[:400],
            "after_text": after_txt[:400],
            "ai_score": round(score, 3),
            "high_score": score >= 0.5,
            "end_to_end_delay": delay_sec,
            "model_version": model_version,
        }
        results.append(record)

    usable = len(results)

    if attempted > 0:
        diff_success = round(fetched / attempted, 3)
    else:
        diff_success = 0.0

    if fetched > 0:
        prose_yield = round(usable / fetched, 3)
    else:
        prose_yield = 0.0

    # Save batch health stats
    batch_summary = {
        "batch_id": batch_id,
        "attempted": attempted,
        "fetched": fetched,
        "usable_prose": usable,
        "diff_success": diff_success,
        "prose_yield": prose_yield,
    }
    with open(METRICS_FILE, "a", encoding="utf-8") as mf:
        mf.write(json.dumps(batch_summary) + "\n")

    # Save scored edits for this batch
    if len(results) > 0:
        out_file = os.path.join(OUTPUT_DIR, f"batch_{batch_id}.jsonl")
        with open(out_file, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"Revisions batch {batch_id}: tried={attempted}, fetched={fetched}, usable={usable} "
        f"| diff_success={diff_success}, prose_yield={prose_yield}"
    )


def save_windows(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    print(f"\n--- 5-minute window summary (batch {batch_id}) ---")
    batch_df.show(truncate=False)

    os.makedirs(WINDOW_DIR, exist_ok=True)
    records = []
    for line in batch_df.toJSON().collect():
        records.append(json.loads(line))

    batch_path = os.path.join(WINDOW_DIR, f"window_batch_{batch_id}.json")
    with open(batch_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    latest_path = os.path.join(WINDOW_DIR, "latest_windows.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def save_sessions(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    # Only keep pages edited at least twice inside the same 2-minute session
    bursts_df = batch_df.filter(col("edit_count") >= 2)
    if bursts_df.isEmpty():
        return

    print(f"\n--- Repeat-edit sessions (batch {batch_id}) ---")
    bursts_df.show(truncate=False)

    os.makedirs(WINDOW_DIR, exist_ok=True)
    records = []
    for line in bursts_df.toJSON().collect():
        records.append(json.loads(line))

    batch_path = os.path.join(WINDOW_DIR, f"session_batch_{batch_id}.json")
    with open(batch_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    latest_path = os.path.join(WINDOW_DIR, "latest_sessions.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def save_sliding(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    os.makedirs(WINDOW_DIR, exist_ok=True)
    records = []
    for line in batch_df.toJSON().collect():
        records.append(json.loads(line))

    latest_path = os.path.join(WINDOW_DIR, "latest_sliding.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"Sliding windows (batch {batch_id}): saved {len(records)} rows -> {latest_path}")


def main():
    spark = (
        SparkSession.builder
        .appName("WikiEditStreaming")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # ------------------------------------------------------------
    # Part A: Read raw Wikimedia events from Marta's raw topic
    # ------------------------------------------------------------
    raw_kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("subscribe", RAW_TOPIC)
        .option("startingOffsets", STARTING_OFFSETS)
        .load()
    )
    raw_df = raw_kafka_df.select(col("value").cast("string").alias("raw_value"))
    json_df = raw_df.withColumn("data", from_json(col("raw_value"), EVENT_SCHEMA))

    # Use JSON 'timestamp' (Unix seconds) as event time, matching kafka/README.md
    parsed_df = json_df.select(
        col("raw_value"),
        col("data"),
        coalesce(col("data.meta.id"), concat(col("data.server_name"), lit("_"), col("data.id"))).alias("event_id"),
        coalesce(timestamp_seconds(col("data.timestamp")), col("data.meta.dt").cast("timestamp")).alias("event_ts"),
        col("data.server_name").alias("server_name"),
        col("data.type").alias("event_type"),
        col("data.namespace").alias("namespace"),
        col("data.bot").alias("bot"),
        trim(regexp_replace(regexp_replace(col("data.title"), "_", " "), r"\s+", " ")).alias("title"),
        col("data.comment").alias("comment"),
        col("data.revision.old").alias("rev_old"),
        col("data.revision.new").alias("rev_new"),
        (col("data.length.new") - col("data.length.old")).alias("byte_delta"),
    )

    parsed_df = parsed_df.withColumn(
        "is_translation",
        when(lower(col("comment")).contains("translat"), True).otherwise(False),
    )

    # Validate records and keep only English Wikipedia article edits
    checked_df = parsed_df.withColumn(
        "error",
        when(col("data").isNull() | col("server_name").isNull(), "invalid JSON")
        .when(
            (col("server_name") != "en.wikipedia.org")
            | (col("event_type") != "edit")
            | (col("namespace") != 0),
            "not enwiki article edit",
        )
        .when(col("event_ts").isNull() | col("rev_new").isNull() | col("rev_old").isNull(), "missing timestamp or revision")
        .otherwise(None),
    )

    invalid_df = checked_df.filter(col("error").isNotNull())

    valid_df = (
        checked_df
        .filter(col("error").isNull())
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicates(["event_id"])
    )

    # Query 1: Save rejected / non-article events (safe with auto_create_topics=false)
    invalid_query = (
        invalid_df.writeStream
        .trigger(processingTime="10 seconds")
        .foreachBatch(save_invalid)
        .option("checkpointLocation", "checkpoints/invalid")
        .start()
    )

    # Query 2: 5-minute tumbling windows by bot flag
    windows_df = (
        valid_df
        .groupBy(window(col("event_ts"), "5 minutes"), col("bot"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
        )
    )

    window_query = (
        windows_df.writeStream
        .outputMode("update")
        .trigger(processingTime="10 seconds")
        .foreachBatch(save_windows)
        .option("checkpointLocation", "checkpoints/windows")
        .start()
    )

    # Query 3: 2-minute session windows per normalized article title (append mode)
    sessions_df = (
        valid_df
        .groupBy(session_window(col("event_ts"), "2 minutes"), col("title"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("bot") == True, 1)).alias("bot_edits"),
            count(when(col("bot") == False, 1)).alias("human_edits"),
        )
    )

    session_query = (
        sessions_df.writeStream
        .outputMode("append")
        .trigger(processingTime="10 seconds")
        .foreachBatch(save_sessions)
        .option("checkpointLocation", "checkpoints/sessions")
        .start()
    )

    # Query 4: 10-minute sliding windows (updated every 2 minutes) by bot flag
    sliding_df = (
        valid_df
        .groupBy(window(col("event_ts"), "10 minutes", "2 minutes"), col("bot"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
        )
    )

    sliding_query = (
        sliding_df.writeStream
        .outputMode("update")
        .trigger(processingTime="10 seconds")
        .foreachBatch(save_sliding)
        .option("checkpointLocation", "checkpoints/sliding")
        .start()
    )

    # ------------------------------------------------------------
    # Part B: Read pre-fetched diffs from Marta's revisions topic
    # (no second MediaWiki API call needed in Spark!)
    # ------------------------------------------------------------
    rev_kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("subscribe", REVISIONS_TOPIC)
        .option("startingOffsets", STARTING_OFFSETS)
        .load()
    )

    revisions_df = (
        rev_kafka_df
        .select(from_json(col("value").cast("string"), REVISION_SCHEMA).alias("r"))
        .select(
            col("r.source").alias("source"),
            col("r.event_id").alias("event_id"),
            col("r.server_name").alias("server_name"),
            col("r.title").alias("title"),
            timestamp_seconds(col("r.timestamp")).alias("event_ts"),
            col("r.bot").alias("bot"),
            col("r.old_revision").alias("old_revision"),
            col("r.new_revision").alias("new_revision"),
            col("r.status").alias("status"),
            col("r.error").alias("error"),
            col("r.removed_words").alias("removed_words"),
            col("r.added_words").alias("added_words"),
            col("r.size_band").alias("size_band"),
            col("r.before").alias("before"),
            col("r.after").alias("after"),
        )
        .filter(col("event_id").isNotNull() & col("new_revision").isNotNull())
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicates(["event_id", "new_revision"])
    )

    # Query 5: Score usable prose diffs and record retrieval health metrics
    score_query = (
        revisions_df.writeStream
        .trigger(processingTime="10 seconds")
        .foreachBatch(score_revisions)
        .option("checkpointLocation", "checkpoints/scored")
        .start()
    )

    print(f"Spark streaming started on {KAFKA_SERVER}")
    print(f"  raw topic       : {RAW_TOPIC} (startingOffsets={STARTING_OFFSETS})")
    print(f"  revisions topic : {REVISIONS_TOPIC} (startingOffsets={STARTING_OFFSETS})")
    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\nStopping Spark...")
    finally:
        for q in (invalid_query, window_query, session_query, sliding_query, score_query):
            if q.isActive:
                q.stop()
        spark.stop()


if __name__ == "__main__":
    main()
