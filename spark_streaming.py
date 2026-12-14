import json
import os
import re
import urllib.request
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg,
    col,
    count,
    expr,
    from_json,
    round as spark_round,
    struct,
    to_json,
    when,
    window,
)
from spark_schema import EVENT_SCHEMA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "ai_detector.joblib")
OUTPUT_EDITS_DIR = os.path.join(BASE_DIR, "output", "scored_edits")
OUTPUT_WINDOWS_DIR = os.path.join(BASE_DIR, "output", "window_metrics")
HEADERS = {"User-Agent": "M2-IASO-Project-Spark/1.0 (student-project)"}

MAX_DIFFS_PER_BATCH = 5  # backpressure cap for MediaWiki Compare API
SCORE_THRESHOLD = 0.50

# Load frozen ML model if available; otherwise use a simple fallback scorer until Marta's model is added
model = None
model_version = "fallback-heuristic-v0"
if os.path.exists(MODEL_PATH):
    import joblib
    model = joblib.load(MODEL_PATH)
    model_version = "frozen-tfidf-v1"


def strip_html(html_text):
    text = re.sub(r"<[^>]+>", " ", html_text or "")
    return re.sub(r"\s+", " ", text).strip()


def fetch_diff_texts(from_rev, to_rev):
    """Fetch before/after prose snippets from MediaWiki Compare API."""
    url = (
        f"https://en.wikipedia.org/w/api.php?action=compare"
        f"&fromrev={int(from_rev)}&torev={int(to_rev)}&format=json"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    body = data.get("compare", {}).get("*", "")
    deleted = " ".join(re.findall(r'<td class="diff-deletedline[^"]*"><div>(.*?)</div></td>', body))
    added = " ".join(re.findall(r'<td class="diff-addedline[^"]*"><div>(.*?)</div></td>', body))
    return strip_html(deleted), strip_html(added)


def score_text(after_text):
    if model is not None:
        return float(model.predict_proba([after_text])[0][1])
    # Fallback heuristic based on prose length & formal markers when no .joblib is present yet
    words = len(after_text.split())
    return round(min(0.95, 0.15 + 0.01 * min(words, 80)), 3)


def enrich_and_score_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    os.makedirs(OUTPUT_EDITS_DIR, exist_ok=True)
    rows = batch_df.limit(MAX_DIFFS_PER_BATCH).collect()
    scored_records = []

    for r in rows:
        try:
            before_txt, after_txt = fetch_diff_texts(r["rev_old"], r["rev_new"])
        except Exception as exc:
            before_txt, after_txt = "", ""
            print(f"[Batch {batch_id}] Diff fetch failed for rev {r['rev_new']}: {exc}")
            continue

        if len(after_txt.split()) < 5:
            continue

        score = score_text(after_txt)
        scored_records.append({
            "event_ts": r["event_ts"].isoformat() if r["event_ts"] else None,
            "server_name": r["server_name"],
            "title": r["title"],
            "page_id": r["page_id"],
            "rev_old": r["rev_old"],
            "rev_new": r["rev_new"],
            "bot": bool(r["bot"]),
            "before_text": before_txt[:400],
            "after_text": after_txt[:400],
            "ai_score": round(score, 3),
            "high_score": score >= SCORE_THRESHOLD,
            "model_version": model_version,
        })

    if scored_records:
        out_path = os.path.join(OUTPUT_EDITS_DIR, f"batch_{batch_id}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in scored_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Batch {batch_id}] Scored {len(scored_records)} prose diffs -> {out_path}")


def main():
    spark = (
        SparkSession.builder
        .appName("WikipediaLiveEditPipeline")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # 1. Read raw Wikimedia events from Kafka
    raw_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "wikimedia-raw")
        .option("startingOffsets", "latest")
        .load()
        .select(col("value").cast("string").alias("raw_value"))
    )

    # 2. Parse JSON and safely cast event timestamp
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

    # 3. Validate & split valid enwiki article edits from invalid/excluded events
    validated_df = parsed_df.withColumn(
        "rejection_reason",
        when(col("data").isNull() | col("server_name").isNull(), "invalid JSON")
        .when(col("event_ts").isNull() | col("rev_new").isNull() | col("rev_old").isNull(), "missing timestamp or revision")
        .when((col("server_name") != "en.wikipedia.org") | (col("event_type") != "edit") | (col("namespace") != 0), "non-enwiki or non-article edit")
        .otherwise(None),
    )

    invalid_df = (
        validated_df
        .filter(col("rejection_reason").isNotNull())
        .select(to_json(struct(col("raw_value"), col("rejection_reason"))).alias("value"))
    )

    valid_df = (
        validated_df
        .filter(col("rejection_reason").isNull())
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicates(["server_name", "rev_new"])
    )

    # Query A: Route invalid/excluded events to Kafka 'wikimedia-invalid'
    invalid_query = (
        invalid_df.writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("topic", "wikimedia-invalid")
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "invalid"))
        .start()
    )

    # Query B: Sampled MediaWiki diff enrichment + ML scoring
    score_query = (
        valid_df.writeStream
        .foreachBatch(enrich_and_score_batch)
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "scored"))
        .start()
    )

    # Query C: 5-minute tumbling windows by bot flag with 2-minute watermark
    windowed_df = (
        valid_df
        .groupBy(window(col("event_ts"), "5 minutes"), col("bot"))
        .agg(
            count("*").alias("edit_count"),
            spark_round(avg("byte_delta"), 1).alias("avg_byte_delta"),
        )
    )

    window_console_query = (
        windowed_df.writeStream
        .outputMode("update")
        .format("console")
        .option("truncate", "false")
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "windows_console"))
        .start()
    )

    window_file_query = (
        windowed_df.writeStream
        .outputMode("append")
        .format("json")
        .option("path", OUTPUT_WINDOWS_DIR)
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "windows_file"))
        .start()
    )

    print("Spark pipeline started (invalid -> Kafka, scored diffs -> output/scored_edits, 5-min windows -> console + output/window_metrics)...")
    try:
        spark.streams.awaitAnyTermination()
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        for q in [invalid_query, score_query, window_console_query, window_file_query]:
            try:
                if q.isActive:
                    q.stop()
            except Exception:
                pass
        spark.stop()
        print("Spark stopped.")


if __name__ == "__main__":
    main()
