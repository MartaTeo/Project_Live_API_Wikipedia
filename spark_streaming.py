import json
import os
import re
import urllib.request
from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, expr, from_json, round as spark_round, struct, to_json, when, window
from spark_schema import EVENT_SCHEMA

KAFKA_SERVER = "localhost:9092"
RAW_TOPIC = "wikimedia-raw"
INVALID_TOPIC = "wikimedia-invalid"
MODEL_PATH = "model/ai_detector.joblib"
OUTPUT_DIR = "output/scored_edits"

# load trained model if it exists, otherwise use a simple fallback score
model = None
model_version = "fallback-v0"
if os.path.exists(MODEL_PATH):
    import joblib
    model = joblib.load(MODEL_PATH)
    model_version = "tfidf-v1"


def clean_html(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def get_diff(rev_old, rev_new):
    url = f"https://en.wikipedia.org/w/api.php?action=compare&fromrev={int(rev_old)}&torev={int(rev_new)}&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "WikiStreamingStudentProject/1.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))

    html = data.get("compare", {}).get("*", "")
    before = " ".join(re.findall(r'<td class="diff-deletedline[^"]*"><div>(.*?)</div></td>', html))
    after = " ".join(re.findall(r'<td class="diff-addedline[^"]*"><div>(.*?)</div></td>', html))
    return clean_html(before), clean_html(after)


def predict_ai_score(text):
    if model is not None:
        return float(model.predict_proba([text])[0][1])
    words = len(text.split())
    return round(min(0.95, 0.15 + 0.01 * min(words, 80)), 3)


def process_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = batch_df.limit(5).collect()  # cap API calls per micro-batch
    results = []

    for r in rows:
        try:
            before_txt, after_txt = get_diff(r["rev_old"], r["rev_new"])
        except Exception as e:
            print(f"batch {batch_id}: diff error for rev {r['rev_new']}: {e}")
            continue

        if len(after_txt.split()) < 5:
            continue

        score = predict_ai_score(after_txt)
        results.append({
            "event_ts": r["event_ts"].isoformat() if r["event_ts"] else None,
            "title": r["title"],
            "page_id": r["page_id"],
            "rev_old": r["rev_old"],
            "rev_new": r["rev_new"],
            "bot": bool(r["bot"]),
            "before_text": before_txt[:400],
            "after_text": after_txt[:400],
            "ai_score": round(score, 3),
            "high_score": score >= 0.5,
            "model_version": model_version,
        })

    if results:
        path = os.path.join(OUTPUT_DIR, f"batch_{batch_id}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"batch {batch_id}: saved {len(results)} scored edits")


def main():
    spark = (
        SparkSession.builder
        .appName("WikiEditStreaming")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # read raw JSON strings from Kafka
    raw_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("subscribe", RAW_TOPIC)
        .option("startingOffsets", "latest")
        .load()
        .select(col("value").cast("string").alias("raw_value"))
    )

    # parse JSON with our schema
    parsed_df = raw_df.select(
        col("raw_value"),
        from_json(col("raw_value"), EVENT_SCHEMA).alias("data"),
    ).select(
        col("raw_value"),
        col("data"),
        expr("try_cast(data.meta.dt AS TIMESTAMP)").alias("event_ts"),
        col("data.server_name").alias("server_name"),
        col("data.type").alias("event_type"),
        col("data.namespace").alias("namespace"),
        col("data.bot").alias("bot"),
        col("data.title").alias("title"),
        col("data.page_id").alias("page_id"),
        col("data.revision.old").alias("rev_old"),
        col("data.revision.new").alias("rev_new"),
        (col("data.length.new") - col("data.length.old")).alias("byte_delta"),
    )

    # keep only valid English Wikipedia article edits
    checked_df = parsed_df.withColumn(
        "error",
        when(col("data").isNull() | col("server_name").isNull(), "invalid JSON")
        .when(col("event_ts").isNull() | col("rev_new").isNull() | col("rev_old").isNull(), "missing timestamp or revision")
        .when((col("server_name") != "en.wikipedia.org") | (col("event_type") != "edit") | (col("namespace") != 0), "not enwiki article edit")
        .otherwise(None),
    )

    invalid_df = (
        checked_df
        .filter(col("error").isNotNull())
        .select(to_json(struct(col("raw_value"), col("error"))).alias("value"))
    )

    valid_df = (
        checked_df
        .filter(col("error").isNull())
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicates(["server_name", "rev_new"])
    )

    # 1. send invalid/skipped events to Kafka DLQ
    invalid_query = (
        invalid_df.writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("topic", INVALID_TOPIC)
        .option("checkpointLocation", "checkpoints/invalid")
        .start()
    )

    # 2. fetch diffs and score a sample of edits
    score_query = (
        valid_df.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", "checkpoints/scored")
        .start()
    )

    # 3. 5-minute tumbling windows by bot flag
    windows_df = (
        valid_df
        .groupBy(window(col("event_ts"), "5 minutes"), col("bot"))
        .agg(
            count("*").alias("edit_count"),
            spark_round(avg("byte_delta"), 1).alias("avg_byte_delta"),
        )
    )

    window_query = (
        windows_df.writeStream
        .outputMode("update")
        .format("console")
        .option("truncate", "false")
        .option("checkpointLocation", "checkpoints/windows")
        .start()
    )

    print("Spark streaming started. Waiting for Wikimedia edits...")
    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\nStopping Spark...")
    finally:
        for q in (invalid_query, score_query, window_query):
            if q.isActive:
                q.stop()
        spark.stop()


if __name__ == "__main__":
    main()
