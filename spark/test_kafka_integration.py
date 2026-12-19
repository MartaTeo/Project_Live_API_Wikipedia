"""
Simple integration test checking that Kafka and Spark work together
using the shared root docker-compose.yml.

Run from the repo root (with Kafka up and replay fixture loaded):
    python3 spark/test_kafka_integration.py
"""

import os
import sys
import pyspark
from kafka import KafkaAdminClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from spark_schema import EVENT_SCHEMA, REVISION_SCHEMA
import spark_streaming

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP") or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:19092")
EXPECTED_TOPICS = [
    "wiki.recentchange.raw.v1",
    "wiki.recentchange.revisions.v1",
    "wiki.replay.raw.v1",
    "wiki.replay.revisions.v1",
]

# Match the Kafka connector jar to the installed PySpark version
spark_version = pyspark.__version__
if spark_version.startswith("4."):
    scala_version = "2.13"
else:
    scala_version = "2.12"
KAFKA_PACKAGE = f"org.apache.spark:spark-sql-kafka-0-10_{scala_version}:{spark_version}"


def main():
    passed = 0
    failed = 0

    # 1. Check Kafka connection and confirm all 4 topics exist
    print("=== Check 1: Kafka topics ===")
    try:
        admin = KafkaAdminClient(bootstrap_servers=KAFKA_SERVER, request_timeout_ms=5000)
        try:
            topics = admin.list_topics()
        finally:
            admin.close()
    except Exception as e:
        print(f"FAIL: could not connect to Kafka at {KAFKA_SERVER}: {e}")
        print("Start Kafka first with: docker compose up -d --wait kafka")
        sys.exit(1)

    missing = []
    for topic in EXPECTED_TOPICS:
        if topic not in topics:
            missing.append(topic)

    if len(missing) == 0:
        print(f"PASS: all 4 topics exist on {KAFKA_SERVER}")
        passed += 1
    else:
        print(f"FAIL: missing topics on {KAFKA_SERVER}: {missing}")
        print("Create them with: docker compose run --rm --no-deps topics")
        sys.exit(1)

    # 2. Read the replay topics with Spark and inspect them
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("TestKafkaSparkIntegration")
        .config("spark.jars.packages", KAFKA_PACKAGE)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        print("\n=== Check 2: Read wiki.replay.raw.v1 with Spark ===")
        raw_kafka_df = (
            spark.read
            .format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_SERVER)
            .option("subscribe", "wiki.replay.raw.v1")
            .option("startingOffsets", "earliest")
            .option("endingOffsets", "latest")
            .load()
        )
        raw_df = (
            raw_kafka_df
            .select(from_json(col("value").cast("string"), EVENT_SCHEMA).alias("data"))
            .select(
                col("data.server_name").alias("server_name"),
                col("data.type").alias("type"),
                col("data.title").alias("title"),
                col("data.bot").alias("bot"),
            )
            .filter(col("server_name").isNotNull())
        )
        raw_df.show(truncate=False)
        raw_count = raw_df.count()

        if raw_count >= 6:
            print(f"PASS: Spark read {raw_count} events from wiki.replay.raw.v1")
            passed += 1
        else:
            print(f"FAIL: expected at least 6 raw replay events, got {raw_count}")
            failed += 1

        print("\n=== Check 3: Run spark_streaming.py cleaning on replay raw events ===")
        raw_text_df = raw_kafka_df.select(col("value").cast("string").alias("raw_value"))
        checked_df = spark_streaming.validate_raw_events(spark_streaming.parse_raw_events(raw_text_df))
        checked_df.select("event_id", "server_name", "event_type", "title", "bot", "error").show(truncate=False)

        valid_count = checked_df.filter(col("error").isNull()).count()
        invalid_count = checked_df.filter(col("error").isNotNull()).count()

        if valid_count >= 2 and invalid_count >= 4:
            print(f"PASS: Spark separated {valid_count} valid enwiki edits and {invalid_count} skipped/non-article events")
            passed += 1
        else:
            print(f"FAIL: expected at least 2 valid and 4 skipped events, got valid={valid_count}, invalid={invalid_count}")
            failed += 1

        print("\n=== Check 4: Read and normalize wiki.replay.revisions.v1 with Spark ===")
        rev_kafka_df = (
            spark.read
            .format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_SERVER)
            .option("subscribe", "wiki.replay.revisions.v1")
            .option("startingOffsets", "earliest")
            .option("endingOffsets", "latest")
            .load()
        )
        rev_df = spark_streaming.parse_revisions(rev_kafka_df).filter(col("status") == "fetched")
        rev_df.select("event_id", "title", "bot", "status", "size_band").show(truncate=False)

        rev_rows = rev_df.collect()
        all_titles_clean = True
        for row in rev_rows:
            if "_" in (row["title"] or ""):
                all_titles_clean = False

        if len(rev_rows) >= 2 and all_titles_clean:
            print(f"PASS: Spark read {len(rev_rows)} fetched diffs from wiki.replay.revisions.v1 with normalized titles")
            passed += 1
        else:
            print(f"FAIL: expected at least 2 fetched diffs with clean titles, got {len(rev_rows)} (clean={all_titles_clean})")
            failed += 1

        print(f"\nDone: {passed} passed, {failed} failed.")
        if failed > 0:
            sys.exit(1)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
