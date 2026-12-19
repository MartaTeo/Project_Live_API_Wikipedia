"""
Simple test script for the Spark pipeline (no Kafka needed).
Checks schemas, cleaning/filtering, deduplication, all 3 windows,
and the revision scoring function step by step.

Run from the repo root:
    python3 spark/test_spark_pipeline.py
"""

import json
import os
import shutil
import sys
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

# Let Python find spark_schema.py and spark_streaming.py inside spark/
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from spark_schema import EVENT_SCHEMA, REVISION_SCHEMA
import spark_streaming


def main():
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("TestSparkPipeline")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    passed = 0
    failed = 0

    try:
        # ------------------------------------------------------------
        # TEST 1: Schema parsing, filtering, title cleanup, translation flag
        # ------------------------------------------------------------
        print("\n=== Test 1: Filtering and cleaning ===")

        bad_json = "NOT_VALID_JSON"

        french_event = json.dumps({
            "meta": {"id": "eu-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 2,
            "timestamp": 1767276120,
            "server_name": "eu.wikipedia.org",
            "wiki": "euwiki",
            "type": "categorize",
            "namespace": 14,
            "bot": True,
            "title": "Kategoria:Test",
            "user": "BotUser",
            "comment": "",
        })

        missing_rev_event = json.dumps({
            "meta": {"id": "no-rev-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 10,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "wiki": "enwiki",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "No Rev Page",
            "user": "Alice",
            "comment": "",
            "revision": {"old": None, "new": 10},
            "length": {"old": 0, "new": 50},
        })

        valid_event = json.dumps({
            "meta": {"id": "ok-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 11,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "wiki": "enwiki",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Fixture_Lake",
            "user": "Alice",
            "comment": "Translated from French",
            "revision": {"old": 10, "new": 11},
            "length": {"old": 100, "new": 182},
        })

        test_rows = [
            (bad_json,),
            (french_event,),
            (missing_rev_event,),
            (valid_event,),
        ]
        raw_df = spark.createDataFrame(test_rows, ["raw_value"])
        json_df = raw_df.withColumn("data", from_json(col("raw_value"), EVENT_SCHEMA))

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

        collected = checked_df.collect()
        row_bad = collected[0]
        row_french = collected[1]
        row_missing_rev = collected[2]
        row_valid = collected[3]

        if (
            row_bad["error"] == "invalid JSON"
            and row_french["error"] == "not enwiki article edit"
            and row_missing_rev["error"] == "missing timestamp or revision"
            and row_valid["error"] is None
            and row_valid["title"] == "Fixture Lake"
            and row_valid["is_translation"] is True
            and row_valid["byte_delta"] == 82
        ):
            print("PASS: bad JSON, French edit, missing revision, title cleanup, and translation flag all work")
            passed += 1
        else:
            print("FAIL: filtering/cleaning returned unexpected values")
            print(collected)
            failed += 1

        # ------------------------------------------------------------
        # TEST 2: Deduplication (meta.id and fallback key)
        # ------------------------------------------------------------
        print("\n=== Test 2: Deduplication ===")

        dup_event_1 = json.dumps({
            "meta": {"id": "same-id-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 100,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Page A",
            "revision": {"old": 99, "new": 100},
            "length": {"old": 100, "new": 120},
        })
        dup_event_2 = dup_event_1

        fallback_event_1 = json.dumps({
            "meta": {"id": None, "dt": "2026-01-01T14:03:00+00:00"},
            "id": 200,
            "timestamp": 1767276180,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Page B",
            "revision": {"old": 199, "new": 200},
            "length": {"old": 100, "new": 120},
        })
        fallback_event_2 = fallback_event_1

        dup_raw_df = spark.createDataFrame(
            [(dup_event_1,), (dup_event_2,), (fallback_event_1,), (fallback_event_2,)],
            ["raw_value"],
        )
        dup_parsed = dup_raw_df.withColumn("data", from_json(col("raw_value"), EVENT_SCHEMA)).select(
            coalesce(col("data.meta.id"), concat(col("data.server_name"), lit("_"), col("data.id"))).alias("event_id"),
            timestamp_seconds(col("data.timestamp")).alias("event_ts"),
            col("data.server_name").alias("server_name"),
            col("data.type").alias("event_type"),
            col("data.namespace").alias("namespace"),
            col("data.bot").alias("bot"),
            trim(regexp_replace(regexp_replace(col("data.title"), "_", " "), r"\s+", " ")).alias("title"),
            col("data.comment").alias("comment"),
            (col("data.length.new") - col("data.length.old")).alias("byte_delta"),
        )
        unique_count = dup_parsed.dropDuplicates(["event_id"]).count()

        if unique_count == 2:
            print("PASS: 4 input rows with duplicates became 2 unique rows")
            passed += 1
        else:
            print(f"FAIL: expected 2 unique rows, got {unique_count}")
            failed += 1

        # ------------------------------------------------------------
        # TEST 3: 5-minute tumbling window
        # ------------------------------------------------------------
        print("\n=== Test 3: 5-minute tumbling window ===")

        win_event_1 = json.dumps({
            "meta": {"id": "w-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 1,
            "timestamp": 1767276120,  # 14:02 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Fixture Lake",
            "comment": "translated paragraph",
            "revision": {"old": 10, "new": 11},
            "length": {"old": 75, "new": 157},
        })
        win_event_2 = json.dumps({
            "meta": {"id": "w-2", "dt": "2026-01-01T14:03:00+00:00"},
            "id": 2,
            "timestamp": 1767276180,  # 14:03 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": True,
            "title": "Fixture_Lake",
            "comment": "bot cleanup",
            "revision": {"old": 11, "new": 12},
            "length": {"old": 157, "new": 75},
        })
        win_event_3 = json.dumps({
            "meta": {"id": "w-3", "dt": "2026-01-01T14:13:00+00:00"},
            "id": 3,
            "timestamp": 1767276780,  # 14:13 UTC (separate session)
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Fixture Lake",
            "comment": "later edit",
            "revision": {"old": 12, "new": 13},
            "length": {"old": 75, "new": 105},
        })
        win_event_4 = json.dumps({
            "meta": {"id": "w-4", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 4,
            "timestamp": 1767276120,  # 14:02 UTC (different article)
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Other Page",
            "comment": "",
            "revision": {"old": 20, "new": 21},
            "length": {"old": 200, "new": 240},
        })

        win_input_df = spark.createDataFrame(
            [(win_event_1,), (win_event_2,), (win_event_3,), (win_event_4,)],
            ["raw_value"],
        )
        events_df = win_input_df.withColumn("data", from_json(col("raw_value"), EVENT_SCHEMA)).select(
            timestamp_seconds(col("data.timestamp")).alias("event_ts"),
            col("data.bot").alias("bot"),
            trim(regexp_replace(regexp_replace(col("data.title"), "_", " "), r"\s+", " ")).alias("title"),
            when(lower(col("data.comment")).contains("translat"), True).otherwise(False).alias("is_translation"),
            (col("data.length.new") - col("data.length.old")).alias("byte_delta"),
        )

        tumbling_df = (
            events_df
            .filter(col("title") == "Fixture Lake")
            .groupBy(window(col("event_ts"), "5 minutes"), col("bot"))
            .agg(
                count("*").alias("edit_count"),
                count(when(col("is_translation") == True, 1)).alias("translation_edits"),
                avg("byte_delta").alias("avg_byte_delta"),
            )
        )
        tumbling_df.show(truncate=False)

        tumbling_rows = tumbling_df.collect()
        found_human_1400 = False
        found_bot_1400 = False
        for r in tumbling_rows:
            if r["bot"] is False and r["edit_count"] == 1 and r["translation_edits"] == 1 and r["avg_byte_delta"] == 82.0:
                found_human_1400 = True
            if r["bot"] is True and r["edit_count"] == 1 and r["avg_byte_delta"] == -82.0:
                found_bot_1400 = True

        if found_human_1400 and found_bot_1400:
            print("PASS: tumbling window grouped human (+82, 1 translation) and bot (-82) correctly")
            passed += 1
        else:
            print("FAIL: tumbling window numbers did not match")
            failed += 1

        # ------------------------------------------------------------
        # TEST 4: 2-minute session window (repeat edits on same page)
        # ------------------------------------------------------------
        print("\n=== Test 4: 2-minute session window ===")

        sessions_df = (
            events_df
            .groupBy(session_window(col("event_ts"), "2 minutes"), col("title"))
            .agg(
                count("*").alias("edit_count"),
                count(when(col("bot") == True, 1)).alias("bot_edits"),
                count(when(col("bot") == False, 1)).alias("human_edits"),
            )
            .filter(col("edit_count") >= 2)
        )
        sessions_df.show(truncate=False)

        session_rows = sessions_df.collect()
        if (
            len(session_rows) == 1
            and session_rows[0]["title"] == "Fixture Lake"
            and session_rows[0]["edit_count"] == 2
            and session_rows[0]["bot_edits"] == 1
            and session_rows[0]["human_edits"] == 1
        ):
            print("PASS: session window caught Fixture Lake / Fixture_Lake burst (1 bot + 1 human)")
            passed += 1
        else:
            print(f"FAIL: unexpected session window rows: {session_rows}")
            failed += 1

        # ------------------------------------------------------------
        # TEST 5: 10-minute sliding window (2-minute slide)
        # ------------------------------------------------------------
        print("\n=== Test 5: 10-minute sliding window (2-min slide) ===")

        single_edit_df = events_df.filter(col("title") == "Other Page")
        sliding_df = (
            single_edit_df
            .groupBy(window(col("event_ts"), "10 minutes", "2 minutes"), col("bot"))
            .agg(count("*").alias("edit_count"))
        )
        sliding_count = sliding_df.count()
        sliding_df.orderBy("window.start").show(truncate=False)

        if sliding_count == 5:
            print("PASS: 1 edit created 5 overlapping 10-min/2-min sliding windows")
            passed += 1
        else:
            print(f"FAIL: expected 5 sliding windows, got {sliding_count}")
            failed += 1

        # ------------------------------------------------------------
        # TEST 6: Revision schema, diff_success, prose_yield, and score
        # ------------------------------------------------------------
        print("\n=== Test 6: Revision schema and scoring ===")

        rev_ok_prose = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "rev-1",
            "server_name": "en.wikipedia.org",
            "title": "Fixture Lake",
            "namespace": 0,
            "timestamp": 1767276120,
            "bot": False,
            "old_revision": 7001,
            "new_revision": 7002,
            "status": "fetched",
            "error": None,
            "removed_words": 0,
            "added_words": 13,
            "size_band": "8–24",
            "before": "The lake lies below the village.",
            "after": "The lake lies below the village. Migrating birds gather near the shore.",
        })
        rev_ok_tiny = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "rev-2",
            "server_name": "en.wikipedia.org",
            "title": "Small Edit",
            "namespace": 0,
            "timestamp": 1767276130,
            "bot": True,
            "old_revision": 8001,
            "new_revision": 8002,
            "status": "fetched",
            "error": None,
            "removed_words": 1,
            "added_words": 1,
            "size_band": None,
            "before": "2020",
            "after": "2021",
        })
        rev_failed = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "rev-3",
            "server_name": "en.wikipedia.org",
            "title": "Failed Edit",
            "namespace": 0,
            "timestamp": 1767276140,
            "bot": False,
            "old_revision": 9001,
            "new_revision": 9002,
            "status": "failed",
            "error": "HTTP 429",
            "removed_words": None,
            "added_words": None,
            "size_band": None,
            "before": None,
            "after": None,
        })

        rev_df = (
            spark.createDataFrame([(rev_ok_prose,), (rev_ok_tiny,), (rev_failed,)], ["value"])
            .select(from_json(col("value"), REVISION_SCHEMA).alias("r"))
            .select(
                col("r.source").alias("source"),
                col("r.event_id").alias("event_id"),
                col("r.title").alias("title"),
                timestamp_seconds(col("r.timestamp")).alias("event_ts"),
                col("r.bot").alias("bot"),
                col("r.old_revision").alias("old_revision"),
                col("r.new_revision").alias("new_revision"),
                col("r.status").alias("status"),
                col("r.removed_words").alias("removed_words"),
                col("r.added_words").alias("added_words"),
                col("r.size_band").alias("size_band"),
                col("r.before").alias("before"),
                col("r.after").alias("after"),
            )
        )

        # Save outputs into a small temporary test folder, then remove it after checking
        test_output_dir = os.path.join(current_dir, "_tmp_test_output")
        if os.path.exists(test_output_dir):
            shutil.rmtree(test_output_dir)
        os.makedirs(test_output_dir, exist_ok=True)

        spark_streaming.OUTPUT_DIR = os.path.join(test_output_dir, "scored_edits")
        spark_streaming.METRICS_FILE = os.path.join(test_output_dir, "batch_metrics.jsonl")
        spark_streaming.score_revisions(rev_df, batch_id=0)

        with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
            metrics = json.loads(f.readline())

        scored_file = os.path.join(spark_streaming.OUTPUT_DIR, "batch_0.jsonl")
        with open(scored_file, "r", encoding="utf-8") as f:
            scored_record = json.loads(f.readline())

        shutil.rmtree(test_output_dir)

        if (
            metrics["attempted"] == 3
            and metrics["fetched"] == 2
            and metrics["usable_prose"] == 1
            and metrics["diff_success"] == 0.667
            and metrics["prose_yield"] == 0.5
            and scored_record["event_id"] == "rev-1"
            and 0.0 <= scored_record["ai_score"] <= 1.0
        ):
            print("PASS: revision metrics (diff_success=0.667, prose_yield=0.5) and scoring work")
            passed += 1
        else:
            print("FAIL: revision metrics or scored record mismatch")
            print("metrics:", metrics)
            print("scored:", scored_record)
            failed += 1

        # ------------------------------------------------------------
        # Final summary
        # ------------------------------------------------------------
        print(f"\nDone: {passed} passed, {failed} failed.")
        if failed > 0:
            sys.exit(1)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
