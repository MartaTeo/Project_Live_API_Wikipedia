"""
Simple integration test checking that Kafka and Spark work together
using the shared root docker-compose.yml.

Run from the repo root (with Kafka up and replay fixture loaded):
    python3 spark/test_kafka_integration.py
"""

import os
import sys
from kafka import KafkaAdminClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from spark_schema import EVENT_SCHEMA, REVISION_SCHEMA

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
EXPECTED_TOPICS = [
    "wiki.recentchange.raw.v1",
    "wiki.recentchange.revisions.v1",
    "wiki.replay.raw.v1",
    "wiki.replay.revisions.v1",
]


def main():
    passed = 0
    failed = 0

    # 1. Check Kafka connection and confirm all 4 topics exist
    print("=== Check 1: Kafka topics ===")
    admin = KafkaAdminClient(bootstrap_servers=KAFKA_SERVER, request_timeout_ms=5000)
    try:
        topics = admin.list_topics()
    finally:
        admin.close()

    missing = []
    for topic in EXPECTED_TOPICS:
        if topic not in topics:
            missing.append(topic)

    if len(missing) == 0:
        print(f"PASS: all 4 topics exist on {KAFKA_SERVER}")
        passed += 1
    else:
        print(f"FAIL: missing topics on {KAFKA_SERVER}: {missing}")
        failed += 1
        sys.exit(1)

    # 2. Read the replay topics with Spark and inspect them
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("TestKafkaSparkIntegration")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        print("\n=== Check 2: Read wiki.replay.raw.v1 with Spark ===")
        raw_df = (
            spark.read
            .format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_SERVER)
            .option("subscribe", "wiki.replay.raw.v1")
            .option("startingOffsets", "earliest")
            .option("endingOffsets", "latest")
            .load()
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

        print("\n=== Check 3: Read wiki.replay.revisions.v1 with Spark ===")
        rev_df = (
            spark.read
            .format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_SERVER)
            .option("subscribe", "wiki.replay.revisions.v1")
            .option("startingOffsets", "earliest")
            .option("endingOffsets", "latest")
            .load()
            .select(from_json(col("value").cast("string"), REVISION_SCHEMA).alias("r"))
            .select(
                col("r.event_id").alias("event_id"),
                col("r.title").alias("title"),
                col("r.bot").alias("bot"),
                col("r.status").alias("status"),
                col("r.size_band").alias("size_band"),
            )
            .filter(col("event_id").isNotNull() & (col("status") == "fetched"))
        )
        rev_df.show(truncate=False)
        rev_count = rev_df.count()

        if rev_count >= 2:
            print(f"PASS: Spark read {rev_count} fetched diffs from wiki.replay.revisions.v1")
            passed += 1
        else:
            print(f"FAIL: expected at least 2 fetched diffs, got {rev_count}")
            failed += 1

        print(f"\nDone: {passed} passed, {failed} failed.")
        if failed > 0:
            sys.exit(1)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
