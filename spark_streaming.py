import html
import json
import os
import re
import time
import urllib.request
from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, from_json, lower, session_window, struct, to_json, when, window
from spark_schema import EVENT_SCHEMA

KAFKA_SERVER = "localhost:9092"
RAW_TOPIC = "wikimedia-raw"
INVALID_TOPIC = "wikimedia-invalid"

MODEL_PATH = "model/ai_detector.joblib"
OUTPUT_DIR = "output/scored_edits"
WINDOW_DIR = "output/window_metrics"
METRICS_FILE = "output/batch_metrics.jsonl"

# Wikimedia asks for a project link in User-Agent so requests are not blocked with HTTP 429
USER_AGENT = "WikiStreamingProject/1.0 (https://github.com/MartaTeo/Project_Live_API_Wikipedia)"

# Load the trained model if we have it; otherwise use a simple placeholder score for now
model = None
model_version = "fallback-v0"
if os.path.exists(MODEL_PATH):
    import joblib
    model = joblib.load(MODEL_PATH)
    model_version = "tfidf-v1"


def clean_html(raw_text):
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_diff(rev_old, rev_new):
    url = (
        "https://en.wikipedia.org/w/api.php?action=compare"
        + f"&fromrev={int(rev_old)}&torev={int(rev_new)}&format=json"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    with urllib.request.urlopen(req, timeout=5) as response:
        body = response.read().decode("utf-8", errors="replace")
        data = json.loads(body)

    diff_html = data.get("compare", {}).get("*", "")

    deleted_parts = re.findall(r'<td class="diff-deletedline[^"]*"><div>(.*?)</div></td>', diff_html)
    added_parts = re.findall(r'<td class="diff-addedline[^"]*"><div>(.*?)</div></td>', diff_html)

    before_text = clean_html(" ".join(deleted_parts))
    after_text = clean_html(" ".join(added_parts))
    return before_text, after_text


def predict_ai_score(text):
    if model is not None:
        prob = model.predict_proba([text])[0][1]
        return float(prob)

    # Simple placeholder score until the offline ML model is added
    word_count = len(text.split())
    score = 0.15 + 0.01 * min(word_count, 80)
    return round(min(0.95, score), 3)


def process_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Only fetch up to 5 diffs per batch so we don't overload Wikipedia's API
    rows = batch_df.limit(5).collect()
    attempted = len(rows)
    fetched = 0
    results = []

    for row in rows:
        try:
            before_txt, after_txt = get_diff(row["rev_old"], row["rev_new"])
            fetched += 1
        except Exception as err:
            print(f"Batch {batch_id}: could not fetch diff for rev {row['rev_new']} ({err})")
            time.sleep(0.5)
            continue

        # Short pause between API calls to avoid HTTP 429 rate limits
        time.sleep(0.4)

        # Skip tiny edits (typos, single numbers) that have fewer than 5 words
        if len(after_txt.split()) < 5:
            continue

        score = predict_ai_score(after_txt)

        if row["event_ts"] is not None:
            event_time_str = row["event_ts"].isoformat()
            delay_sec = round(time.time() - row["event_ts"].timestamp(), 2)
        else:
            event_time_str = None
            delay_sec = None

        comment_txt = ""
        if row["comment"] is not None:
            comment_txt = row["comment"]

        record = {
            "event_ts": event_time_str,
            "title": row["title"],
            "page_id": row["page_id"],
            "rev_old": row["rev_old"],
            "rev_new": row["rev_new"],
            "bot": bool(row["bot"]),
            "comment": comment_txt[:200],
            "is_translation": bool(row["is_translation"]),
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
        f"Batch {batch_id}: tried={attempted}, fetched={fetched}, usable={usable} "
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

    # Only show articles edited at least twice inside the same 2-minute session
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
    # Use ERROR log level so Spark internal checkpoint warnings don't clutter the terminal
    spark.sparkContext.setLogLevel("ERROR")

    # Step 1: Read raw messages from Kafka
    kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("subscribe", RAW_TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )
    raw_df = kafka_df.select(col("value").cast("string").alias("raw_value"))

    # Step 2: Parse JSON using our schema and extract the fields we need
    json_df = raw_df.withColumn("data", from_json(col("raw_value"), EVENT_SCHEMA))

    parsed_df = json_df.select(
        col("raw_value"),
        col("data"),
        col("data.meta.dt").cast("timestamp").alias("event_ts"),
        col("data.server_name").alias("server_name"),
        col("data.type").alias("event_type"),
        col("data.namespace").alias("namespace"),
        col("data.bot").alias("bot"),
        col("data.title").alias("title"),
        col("data.page_id").alias("page_id"),
        col("data.comment").alias("comment"),
        col("data.revision.old").alias("rev_old"),
        col("data.revision.new").alias("rev_new"),
        (col("data.length.new") - col("data.length.old")).alias("byte_delta"),
    )

    # Mark edits whose comment mentions translation
    parsed_df = parsed_df.withColumn(
        "is_translation",
        when(lower(col("comment")).contains("translat"), True).otherwise(False),
    )

    # Step 3: Validate records and keep only English Wikipedia article edits
    checked_df = parsed_df.withColumn(
        "error",
        when(col("data").isNull() | col("server_name").isNull(), "invalid JSON")
        .when(col("event_ts").isNull() | col("rev_new").isNull() | col("rev_old").isNull(), "missing timestamp or revision")
        .when(
            (col("server_name") != "en.wikipedia.org")
            | (col("event_type") != "edit")
            | (col("namespace") != 0),
            "not enwiki article edit",
        )
        .otherwise(None),
    )

    # Bad or non-English-article events go to the invalid Kafka topic (DLQ)
    invalid_df = (
        checked_df
        .filter(col("error").isNotNull())
        .select(to_json(struct(col("raw_value"), col("error"))).alias("value"))
    )

    # Valid English Wikipedia edits: add 2-minute watermark and remove duplicates
    valid_df = (
        checked_df
        .filter(col("error").isNull())
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicates(["server_name", "rev_new"])
    )

    # Query 1: Send rejected events to 'wikimedia-invalid'
    invalid_query = (
        invalid_df.writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("topic", INVALID_TOPIC)
        .option("checkpointLocation", "checkpoints/invalid")
        .start()
    )

    # Query 2: Every 10 seconds, fetch up to 5 diffs from Wikipedia and score them
    score_query = (
        valid_df.writeStream
        .trigger(processingTime="10 seconds")
        .foreachBatch(process_batch)
        .option("checkpointLocation", "checkpoints/scored")
        .start()
    )

    # Query 3: 5-minute tumbling windows comparing bot vs human (non-bot) edits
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

    # Query 4: Session windows per article title (2-minute inactivity gap)
    # Helps catch bursts of repeat edits or a human editing right after a bot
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

    # Query 5: 10-minute sliding window updated every 2 minutes (moving trend by bot flag)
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

    print("Spark streaming started. Waiting for English Wikipedia edits...")
    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\nStopping Spark...")
    finally:
        for q in (invalid_query, score_query, window_query, session_query, sliding_query):
            if q.isActive:
                q.stop()
        spark.stop()


if __name__ == "__main__":
    main()
