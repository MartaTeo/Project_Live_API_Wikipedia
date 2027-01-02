"""
Simple test script for the Spark pipeline (no Kafka needed).
Calls the real parsing, validation, and scoring functions from spark_streaming.py
and checks deduplication, edge cases, and all 3 windows step by step.

Run from the repo root:
    python3 spark/test_spark_pipeline.py
"""

import json
import os
import shutil
import socket
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, max as spark_max, session_window, when, window

# Let Python find spark_streaming.py inside spark/
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import spark_streaming


def main():
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("TestSparkPipeline")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    passed = 0
    failed = 0

    try:
        # ------------------------------------------------------------
        # TEST 1: Filtering, title cleanup, translation flag, bad revisions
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

        same_rev_event = json.dumps({
            "meta": {"id": "same-rev-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 12,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "wiki": "enwiki",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Same Rev Page",
            "user": "Alice",
            "comment": "",
            "revision": {"old": 50, "new": 50},
            "length": {"old": 100, "new": 100},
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

        raw_df = spark.createDataFrame(
            [(bad_json,), (french_event,), (missing_rev_event,), (same_rev_event,), (valid_event,)],
            ["raw_value"],
        )
        parsed_df = spark_streaming.parse_raw_events(raw_df)
        checked_df = spark_streaming.validate_raw_events(parsed_df)

        collected = checked_df.collect()
        row_bad = collected[0]
        row_french = collected[1]
        row_missing_rev = collected[2]
        row_same_rev = collected[3]
        row_valid = collected[4]

        if (
            row_bad["error"] == "invalid JSON"
            and row_french["error"] == "not enwiki article edit"
            and row_missing_rev["error"] == "missing or invalid timestamp/revision"
            and row_same_rev["error"] == "missing or invalid timestamp/revision"
            and row_valid["error"] is None
            and row_valid["title"] == "Fixture Lake"
            and row_valid["is_translation"] is True
            and row_valid["byte_delta"] == 82
        ):
            print("PASS: bad JSON, non-enwiki edit, missing/same revisions, title cleanup, and translation flag all work")
            passed += 1
        else:
            print("FAIL: filtering/cleaning returned unexpected values")
            print(collected)
            failed += 1

        # ------------------------------------------------------------
        # TEST 2: Deduplication (meta.id and fallback "server_name:id")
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
            "meta": {"id": "", "dt": "2026-01-01T14:03:00+00:00"},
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
        dup_parsed = spark_streaming.parse_raw_events(dup_raw_df)
        unique_rows = dup_parsed.dropDuplicates(["event_id"]).collect()

        event_ids = []
        for row in unique_rows:
            event_ids.append(row["event_id"])

        if len(unique_rows) == 2 and "same-id-1" in event_ids and "en.wikipedia.org:200" in event_ids:
            print("PASS: 4 input rows with duplicates became 2 unique rows (matching Marta's server:id fallback)")
            passed += 1
        else:
            print(f"FAIL: expected 2 unique rows with fallback ID, got {event_ids}")
            failed += 1

        # ------------------------------------------------------------
        # TEST 3: Missing bot flag (None != False) and missing title fallback
        # ------------------------------------------------------------
        print("\n=== Test 3: Missing bot flag and missing title fallback ===")

        missing_fields_event = json.dumps({
            "meta": {"id": "missing-meta-1", "dt": "2026-01-01T14:04:00+00:00"},
            "id": 300,
            "timestamp": 1767276240,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": None,
            "title": "   ",
            "comment": None,
            "revision": {"old": 299, "new": 300},
            "length": {"old": 100, "new": 150},
        })

        edge_raw_df = spark.createDataFrame([(missing_fields_event,)], ["raw_value"])
        edge_checked = spark_streaming.validate_raw_events(spark_streaming.parse_raw_events(edge_raw_df))
        edge_row = edge_checked.collect()[0]

        if (
            edge_row["error"] is None
            and edge_row["bot"] is None
            and edge_row["title"] == "missing-meta-1"
            and edge_row["is_translation"] is False
        ):
            print("PASS: missing bot stays None (distinct from False) and blank title falls back to event_id")
            passed += 1
        else:
            print("FAIL: missing bot or title fallback did not behave as expected")
            print(edge_row)
            failed += 1

        # ------------------------------------------------------------
        # TEST 4: 5-minute tumbling window
        # ------------------------------------------------------------
        print("\n=== Test 4: 5-minute tumbling window ===")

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
        events_df = spark_streaming.validate_raw_events(spark_streaming.parse_raw_events(win_input_df))
        events_df = events_df.filter(col("error").isNull())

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
        # TEST 5: 2-minute session window (repeat edits on same page)
        # ------------------------------------------------------------
        print("\n=== Test 5: 2-minute session window ===")

        sessions_df = (
            events_df
            .groupBy(session_window(col("event_ts"), "2 minutes"), col("title"))
            .agg(
                count("*").alias("edit_count"),
                count(when(col("bot") == True, 1)).alias("bot_edits"),
                count(when(col("bot") == False, 1)).alias("human_edits"),
                count(when(col("bot").isNull(), 1)).alias("unknown_bot_edits"),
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
            and session_rows[0]["unknown_bot_edits"] == 0
        ):
            print("PASS: session window caught Fixture Lake / Fixture_Lake burst (1 bot + 1 human)")
            passed += 1
        else:
            print(f"FAIL: unexpected session window rows: {session_rows}")
            failed += 1

        # ------------------------------------------------------------
        # TEST 6: 10-minute sliding window (2-minute slide)
        # ------------------------------------------------------------
        print("\n=== Test 6: 10-minute sliding window (2-min slide) ===")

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
        # TEST 7: Replay revision parsing, title normalization, per-bot metrics
        # ------------------------------------------------------------
        print("\n=== Test 7: Replay revision parsing and per-bot metrics ===")

        rev_ok_prose = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "rev-1",
            "server_name": "en.wikipedia.org",
            "title": "Fixture_Lake",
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
            "title": "Small_Edit",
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
            "title": "Failed_Edit",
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

        rev_raw_df = spark.createDataFrame([(rev_ok_prose,), (rev_ok_tiny,), (rev_failed,)], ["value"])
        rev_df = spark_streaming.parse_revisions(rev_raw_df)

        # Save outputs into a small temporary test folder, then remove it after checking
        old_output_dir = spark_streaming.OUTPUT_DIR
        old_metrics_file = spark_streaming.METRICS_FILE
        old_window_dir_global = spark_streaming.WINDOW_DIR
        test_output_dir = os.path.join(current_dir, "_tmp_test_output")
        if os.path.exists(test_output_dir):
            shutil.rmtree(test_output_dir)
        os.makedirs(test_output_dir, exist_ok=True)

        try:
            spark_streaming.OUTPUT_DIR = os.path.join(test_output_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(test_output_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(test_output_dir, "window_metrics")
            spark_streaming.score_revisions(rev_df, batch_id=0)

            with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
                metrics = json.loads(f.readline())

            scored_file = os.path.join(spark_streaming.OUTPUT_DIR, "batch_0.jsonl")
            with open(scored_file, "r", encoding="utf-8") as f:
                scored_record = json.loads(f.readline())
        finally:
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(test_output_dir):
                shutil.rmtree(test_output_dir)

        expected_score_key = f"en.wikipedia.org:7002:{spark_streaming.model_version}"
        if (
            metrics["attempted"] == 3
            and metrics["fetched"] == 2
            and metrics["usable_prose"] == 1
            and metrics["diff_success"] == 0.667
            and metrics["prose_yield"] == 0.5
            and metrics["bot_attempted"] == 1
            and metrics["bot_fetched"] == 1
            and metrics["bot_diff_success"] == 1.0
            and metrics["human_attempted"] == 2
            and metrics["human_fetched"] == 1
            and metrics["human_diff_success"] == 0.5
            and scored_record["title"] == "Fixture Lake"
            and scored_record["score_key"] == expected_score_key
            and scored_record["end_to_end_delay"] is None
            and 0.0 <= scored_record["ai_score"] <= 1.0
        ):
            print("PASS: replay revisions normalized title, computed per-bot metrics, set score_key, and left replay delay as None")
            passed += 1
        else:
            print("FAIL: replay revision metrics or scored record mismatch")
            print("metrics:", metrics)
            print("scored:", scored_record)
            failed += 1

        # ------------------------------------------------------------
        # TEST 8: Live end_to_end_delay and high_score_share
        # ------------------------------------------------------------
        print("\n=== Test 8: Live end_to_end_delay and high_score_share ===")

        recent_ts = int(time.time()) - 5
        long_text = " ".join(["word"] * 50)  # placeholder score = 0.15 + 0.50 = 0.65 (>= 0.5)

        live_rev = json.dumps({
            "schema_version": 1,
            "source": "live",
            "event_id": "live-1",
            "server_name": "en.wikipedia.org",
            "title": "Live_Article",
            "namespace": 0,
            "timestamp": recent_ts,
            "bot": False,
            "old_revision": 1001,
            "new_revision": 1002,
            "status": "fetched",
            "error": None,
            "removed_words": 0,
            "added_words": 50,
            "size_band": "25–74",
            "before": "Old line.",
            "after": long_text,
        })

        live_rev_df = spark_streaming.parse_revisions(spark.createDataFrame([(live_rev,)], ["value"]))

        if os.path.exists(test_output_dir):
            shutil.rmtree(test_output_dir)
        os.makedirs(test_output_dir, exist_ok=True)

        old_model = spark_streaming.model
        old_version = spark_streaming.model_version
        old_live_threshold = spark_streaming.AI_THRESHOLD
        try:
            spark_streaming.model = None
            spark_streaming.model_version = "fallback-v0"
            spark_streaming.AI_THRESHOLD = 0.5
            spark_streaming.OUTPUT_DIR = os.path.join(test_output_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(test_output_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(test_output_dir, "window_metrics")
            spark_streaming.score_revisions(live_rev_df, batch_id=1)

            with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
                live_metrics = json.loads(f.readline())

            live_scored_file = os.path.join(spark_streaming.OUTPUT_DIR, "batch_1.jsonl")
            with open(live_scored_file, "r", encoding="utf-8") as f:
                live_record = json.loads(f.readline())
        finally:
            spark_streaming.model = old_model
            spark_streaming.model_version = old_version
            spark_streaming.AI_THRESHOLD = old_live_threshold
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(test_output_dir):
                shutil.rmtree(test_output_dir)

        delay = live_record["end_to_end_delay"]
        if (
            live_record["title"] == "Live Article"
            and live_record["high_score"] is True
            and delay is not None
            and 0.0 <= delay <= 60.0
            and live_metrics["human_high_score_share"] == 1.0
        ):
            print(f"PASS: live event computed real end_to_end_delay ({delay}s) and human_high_score_share=1.0")
            passed += 1
        else:
            print("FAIL: live delay or high_score_share mismatch")
            print("metrics:", live_metrics)
            print("scored:", live_record)
            failed += 1

        # ------------------------------------------------------------
        # TEST 9: Multi-batch window merge, null keys, provisional vs closed
        # ------------------------------------------------------------
        print("\n=== Test 9: Multi-batch window sinks (merge, nulls, provisional vs closed) ===")

        # Batch 0 (14:00-14:05 UTC): human edit, bot edit, and unknown-bot edit with null length
        b0_human = json.dumps({
            "meta": {"id": "mb-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 1,
            "timestamp": 1767276120,  # 14:02:00 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Page Alpha",
            "comment": "",
            "revision": {"old": 10, "new": 11},
            "length": {"old": 100, "new": 150},
        })
        b0_bot = json.dumps({
            "meta": {"id": "mb-2", "dt": "2026-01-01T14:03:00+00:00"},
            "id": 2,
            "timestamp": 1767276180,  # 14:03:00 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": True,
            "title": "Page Alpha",
            "comment": "",
            "revision": {"old": 11, "new": 12},
            "length": {"old": 150, "new": 120},
        })
        b0_null_bot = json.dumps({
            "meta": {"id": "mb-3", "dt": "2026-01-01T14:03:30+00:00"},
            "id": 3,
            "timestamp": 1767276210,  # 14:03:30 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": None,
            "title": "Single Page",
            "comment": "",
            "revision": {"old": 20, "new": 21},
        })

        # Batch 1 (14:05-14:10 UTC): ONLY human edits at 14:08:00 and 14:08:30 UTC
        # Watermark moves to 14:08:30 - 2 min = 14:06:30 UTC, which closes [14:00, 14:05)
        b1_human_1 = json.dumps({
            "meta": {"id": "mb-4", "dt": "2026-01-01T14:08:00+00:00"},
            "id": 4,
            "timestamp": 1767276480,  # 14:08:00 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Page Beta",
            "comment": "",
            "revision": {"old": 30, "new": 31},
            "length": {"old": 200, "new": 240},
        })
        b1_human_2 = json.dumps({
            "meta": {"id": "mb-5", "dt": "2026-01-01T14:08:30+00:00"},
            "id": 5,
            "timestamp": 1767276510,  # 14:08:30 UTC
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Page Beta",
            "comment": "",
            "revision": {"old": 31, "new": 32},
            "length": {"old": 240, "new": 260},
        })

        b0_events = spark_streaming.parse_raw_events(
            spark.createDataFrame([(b0_human,), (b0_bot,), (b0_null_bot,)], ["raw_value"])
        )
        b1_events = spark_streaming.parse_raw_events(
            spark.createDataFrame([(b1_human_1,), (b1_human_2,)], ["raw_value"])
        )

        b0_tumbling = b0_events.groupBy(window(col("event_ts"), "5 minutes"), col("bot")).agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
            spark_max("event_ts").alias("last_event_ts"),
        )
        b1_tumbling = b1_events.groupBy(window(col("event_ts"), "5 minutes"), col("bot")).agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
            spark_max("event_ts").alias("last_event_ts"),
        )

        b0_sliding = b0_events.filter(col("bot") == True).groupBy(
            window(col("event_ts"), "10 minutes", "2 minutes"), col("bot")
        ).agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
            spark_max("event_ts").alias("last_event_ts"),
        )
        b1_sliding = b1_events.groupBy(
            window(col("event_ts"), "10 minutes", "2 minutes"), col("bot")
        ).agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
            spark_max("event_ts").alias("last_event_ts"),
        )

        b0_sessions = b0_events.groupBy(session_window(col("event_ts"), "2 minutes"), col("title")).agg(
            count("*").alias("edit_count"),
            count(when(col("bot") == True, 1)).alias("bot_edits"),
            count(when(col("bot") == False, 1)).alias("human_edits"),
            count(when(col("bot").isNull(), 1)).alias("unknown_bot_edits"),
        )
        b1_sessions = b1_events.groupBy(session_window(col("event_ts"), "2 minutes"), col("title")).agg(
            count("*").alias("edit_count"),
            count(when(col("bot") == True, 1)).alias("bot_edits"),
            count(when(col("bot") == False, 1)).alias("human_edits"),
            count(when(col("bot").isNull(), 1)).alias("unknown_bot_edits"),
        )

        old_window_dir = spark_streaming.WINDOW_DIR
        test_window_dir = os.path.join(current_dir, "_tmp_test_windows")
        if os.path.exists(test_window_dir):
            shutil.rmtree(test_window_dir)

        try:
            spark_streaming.WINDOW_DIR = test_window_dir

            # Run batch 0 then batch 1 for all 3 sinks
            spark_streaming.save_windows(b0_tumbling, batch_id=0)
            spark_streaming.save_windows(b1_tumbling, batch_id=1)

            spark_streaming.save_sliding(b0_sliding, batch_id=0)
            spark_streaming.save_sliding(b1_sliding, batch_id=1)

            spark_streaming.save_sessions(b0_sessions, batch_id=0)
            spark_streaming.save_sessions(b1_sessions, batch_id=1)

            with open(os.path.join(test_window_dir, "latest_windows.json"), "r", encoding="utf-8") as f:
                win_data = json.load(f)
            with open(os.path.join(test_window_dir, "latest_sliding.json"), "r", encoding="utf-8") as f:
                slide_data = json.load(f)
            with open(os.path.join(test_window_dir, "latest_sessions.json"), "r", encoding="utf-8") as f:
                sess_data = json.load(f)

            leftover_tmp = []
            for name in os.listdir(test_window_dir):
                if name.endswith(".tmp"):
                    leftover_tmp.append(name)
        finally:
            spark_streaming.WINDOW_DIR = old_window_dir
            if os.path.exists(test_window_dir):
                shutil.rmtree(test_window_dir)

        # Check tumbling windows: 4 rows kept (3 closed from 14:00-14:05 + 1 provisional from 14:05-14:10)
        null_bot_row_ok = False
        closed_count = 0
        provisional_count = 0
        for rec in win_data:
            if rec["status"] == "closed":
                closed_count += 1
            elif rec["status"] == "provisional":
                provisional_count += 1
            if (
                "bot" in rec
                and rec["bot"] is None
                and "avg_byte_delta" in rec
                and rec["avg_byte_delta"] is None
                and rec["window"]["start"] == "2026-01-01T14:00:00Z"
            ):
                null_bot_row_ok = True

        session_titles = []
        for rec in sess_data:
            session_titles.append(rec["title"])

        if (
            len(win_data) == 4
            and closed_count == 3
            and provisional_count == 1
            and null_bot_row_ok
            and len(slide_data) == 10
            and len(sess_data) == 2
            and "Page Alpha" in session_titles
            and "Page Beta" in session_titles
            and len(leftover_tmp) == 0
        ):
            print("PASS: multi-batch windows merged cleanly, preserved null keys, tagged closed/provisional, and wrote atomically")
            passed += 1
        else:
            print("FAIL: multi-batch window sink check failed")
            print("win_data:", win_data)
            print("slide_count:", len(slide_data))
            print("sess_data:", sess_data)
            print("leftover_tmp:", leftover_tmp)
            failed += 1

        # ------------------------------------------------------------
        # TEST 10: Retry & replay idempotency (score_key and batch_id)
        # ------------------------------------------------------------
        print("\n=== Test 10: Retry and replay idempotency ===")

        rev_second = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "rev-4",
            "server_name": "en.wikipedia.org",
            "title": "Fixture_Lake",
            "namespace": 0,
            "timestamp": 1767276180,
            "bot": True,
            "old_revision": 7002,
            "new_revision": 7003,
            "status": "fetched",
            "error": None,
            "removed_words": 13,
            "added_words": 0,
            "size_band": "8–24",
            "before": "The lake lies below the village. Migrating birds gather near the shore.",
            "after": "The lake lies below the village.",
        })
        rev_second_df = spark_streaming.parse_revisions(spark.createDataFrame([(rev_second,)], ["value"]))

        idem_dir = os.path.join(current_dir, "_tmp_test_idem")
        if os.path.exists(idem_dir):
            shutil.rmtree(idem_dir)
        os.makedirs(idem_dir, exist_ok=True)

        try:
            spark_streaming.OUTPUT_DIR = os.path.join(idem_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(idem_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(idem_dir, "window_metrics")

            # 1. Run batch 0 twice (simulates a crash/retry before checkpoint commit)
            spark_streaming.score_revisions(rev_df, batch_id=0)
            spark_streaming.score_revisions(rev_df, batch_id=0)

            metrics_after_retry = []
            with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        metrics_after_retry.append(json.loads(line))

            scores_after_retry = []
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        scores_after_retry.append(json.loads(line))

            # 2. Replay the exact same revision under a new batch_id=1 (should NOT inflate scores.jsonl)
            spark_streaming.score_revisions(rev_df, batch_id=1)

            scores_after_replay = []
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        scores_after_replay.append(json.loads(line))

            # 3. Add a genuinely new revision (7003) under batch_id=2 (should grow scores.jsonl to 2)
            spark_streaming.score_revisions(rev_second_df, batch_id=2)

            final_metrics = []
            with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        final_metrics.append(json.loads(line))

            final_scores = []
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        final_scores.append(json.loads(line))

            leftover_tmp = []
            for root_dir, _, files in os.walk(idem_dir):
                for name in files:
                    if name.endswith(".tmp"):
                        leftover_tmp.append(name)
        finally:
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(idem_dir):
                shutil.rmtree(idem_dir)

        final_keys = []
        for s in final_scores:
            final_keys.append(s["score_key"])

        if (
            len(metrics_after_retry) == 1
            and len(scores_after_retry) == 1
            and len(scores_after_replay) == 1
            and len(final_metrics) == 3
            and len(final_scores) == 2
            and final_scores[0]["event_ts"] == "2026-01-01T14:02:00Z"
            and final_scores[1]["event_ts"] == "2026-01-01T14:03:00Z"
            and len(set(final_keys)) == 2
            and len(leftover_tmp) == 0
        ):
            print("PASS: retries did not duplicate batch_metrics.jsonl and replays did not inflate scores.jsonl")
            passed += 1
        else:
            print("FAIL: retry/replay idempotency check failed")
            print("metrics_after_retry:", len(metrics_after_retry))
            print("scores_after_retry:", len(scores_after_retry))
            print("scores_after_replay:", len(scores_after_replay))
            print("final_metrics:", len(final_metrics))
            print("final_scores:", final_scores)
            print("leftover_tmp:", leftover_tmp)
            failed += 1

        # ------------------------------------------------------------
        # TEST 11: SQL NULL logic, timestamp <= 0, and sha2 event_id fallback
        # ------------------------------------------------------------
        print("\n=== Test 11: SQL NULL validation, timestamp <= 0, and sha2 fallback ===")

        missing_server_event = json.dumps({
            "meta": {"id": "no-srv-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 1,
            "timestamp": 1767276120,
            "server_name": None,
            "type": "edit",
            "namespace": 0,
        })

        null_type_event = json.dumps({
            "meta": {"id": "null-type-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 2,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": None,
            "namespace": 0,
            "bot": False,
            "title": "Null Type Page",
            "revision": {"old": 10, "new": 11},
        })

        null_ns_event = json.dumps({
            "meta": {"id": "null-ns-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 3,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": None,
            "bot": False,
            "title": "Null NS Page",
            "revision": {"old": 10, "new": 11},
        })

        zero_ts_with_meta_dt = json.dumps({
            "meta": {"id": "zero-ts-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 4,
            "timestamp": 0,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Zero TS Page",
            "revision": {"old": 10, "new": 11},
        })

        neg_ts_no_meta_dt = json.dumps({
            "meta": {"id": "neg-ts-1", "dt": None},
            "id": 5,
            "timestamp": -5,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Neg TS Page",
            "revision": {"old": 10, "new": 11},
        })

        no_ids_event_1 = json.dumps({
            "meta": {"id": None, "dt": "2026-01-01T14:02:00+00:00"},
            "id": None,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "No ID Page 1",
            "revision": {"old": 10, "new": 11},
        })

        no_ids_event_2 = json.dumps({
            "meta": {"id": None, "dt": "2026-01-01T14:02:00+00:00"},
            "id": None,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "No ID Page 2",
            "revision": {"old": 12, "new": 13},
        })

        edge_df = spark.createDataFrame(
            [
                (missing_server_event,),
                (null_type_event,),
                (null_ns_event,),
                (zero_ts_with_meta_dt,),
                (neg_ts_no_meta_dt,),
                (no_ids_event_1,),
                (no_ids_event_2,),
            ],
            ["raw_value"],
        )
        edge_rows = spark_streaming.validate_raw_events(spark_streaming.parse_raw_events(edge_df)).collect()

        r_no_srv = edge_rows[0]
        r_null_type = edge_rows[1]
        r_null_ns = edge_rows[2]
        r_zero_ts = edge_rows[3]
        r_neg_ts = edge_rows[4]
        r_no_id_1 = edge_rows[5]
        r_no_id_2 = edge_rows[6]

        # Also check parse_revisions treats timestamp=0 as None (not 1970-01-01)
        zero_ts_rev = json.dumps({
            "schema_version": 1,
            "source": "live",
            "event_id": "rev-zero-ts",
            "server_name": "en.wikipedia.org",
            "title": "Zero_TS_Rev",
            "namespace": 0,
            "timestamp": 0,
            "bot": False,
            "old_revision": 100,
            "new_revision": 101,
            "status": "fetched",
        })
        zero_ts_rev_row = spark_streaming.parse_revisions(
            spark.createDataFrame([(zero_ts_rev,)], ["value"])
        ).collect()[0]

        if (
            r_no_srv["error"] == "missing server_name"
            and r_null_type["error"] == "not enwiki article edit"
            and r_null_ns["error"] == "not enwiki article edit"
            and r_zero_ts["error"] is None
            and spark_streaming.format_utc(r_zero_ts["event_ts"]) == "2026-01-01T14:02:00Z"
            and r_neg_ts["error"] == "missing or invalid timestamp/revision"
            and r_neg_ts["event_ts"] is None
            and r_no_id_1["error"] is None
            and r_no_id_2["error"] is None
            and len(r_no_id_1["event_id"]) == 64
            and r_no_id_1["event_id"] != r_no_id_2["event_id"]
            and zero_ts_rev_row["event_ts"] is None
        ):
            print("PASS: SQL null type/namespace rejected, timestamp <= 0 handled, and sha2 fallback kept events distinct")
            passed += 1
        else:
            print("FAIL: Test 11 edge-case check failed")
            print(edge_rows)
            print("zero_ts_rev_row:", zero_ts_rev_row)
            failed += 1

        # ------------------------------------------------------------
        # TEST 12: Stage counts vs DLQ, 5-min score windows, full long excerpts (>1600 chars), pure deletion, threshold
        # ------------------------------------------------------------
        print("\n=== Test 12: Stage counts vs DLQ, score windows, long text (>1600 chars), and pure deletions ===")

        bug5_dir = os.path.join(current_dir, "_tmp_test_bug5")
        if os.path.exists(bug5_dir):
            shutil.rmtree(bug5_dir)
        os.makedirs(bug5_dir, exist_ok=True)

        old_invalid_dir = spark_streaming.INVALID_DIR
        old_stage_file = spark_streaming.STAGE_COUNTS_FILE
        old_threshold = spark_streaming.AI_THRESHOLD
        old_b5_version = spark_streaming.model_version

        try:
            spark_streaming.INVALID_DIR = os.path.join(bug5_dir, "invalid_events")
            spark_streaming.STAGE_COUNTS_FILE = os.path.join(bug5_dir, "stage_counts.jsonl")
            spark_streaming.OUTPUT_DIR = os.path.join(bug5_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(bug5_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(bug5_dir, "window_metrics")
            spark_streaming.model = None
            spark_streaming.model_version = "fallback-v0"
            spark_streaming.AI_THRESHOLD = 0.8

            # Part A: mix of valid enwiki edit + normal French edit + broken JSON
            stage_raw_df = spark.createDataFrame(
                [(valid_event,), (french_event,), (bad_json,)],
                ["raw_value"],
            )
            stage_checked_df = spark_streaming.validate_raw_events(spark_streaming.parse_raw_events(stage_raw_df))
            spark_streaming.save_invalid(stage_checked_df, batch_id=0)

            with open(spark_streaming.STAGE_COUNTS_FILE, "r", encoding="utf-8") as f:
                stage_row = json.loads(f.readline())

            dlq_rows = []
            dlq_file = os.path.join(spark_streaming.INVALID_DIR, "invalid_batch_0.jsonl")
            with open(dlq_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        dlq_rows.append(json.loads(line))

            # Part B: long >2000-char prose edit (75+), pure deletion (after=""), and failed diff
            long_prose = " ".join(["sentence"] * 250)  # > 2000 chars, must not be truncated at 1600
            rev_long = json.dumps({
                "schema_version": 1,
                "source": "replay",
                "event_id": "b5-1",
                "server_name": "en.wikipedia.org",
                "title": "Long_Article",
                "namespace": 0,
                "timestamp": 1767276120,  # 14:02 UTC
                "bot": False,
                "old_revision": 5001,
                "new_revision": 5002,
                "status": "fetched",
                "error": None,
                "removed_words": 0,
                "added_words": 250,
                "size_band": "75+",
                "before": "Short intro.",
                "after": long_prose,
            })
            rev_pure_del = json.dumps({
                "schema_version": 1,
                "source": "replay",
                "event_id": "b5-2",
                "server_name": "en.wikipedia.org",
                "title": "Deleted_Paragraph",
                "namespace": 0,
                "timestamp": 1767276180,  # 14:03 UTC
                "bot": True,
                "old_revision": 6001,
                "new_revision": 6002,
                "status": "fetched",
                "error": None,
                "removed_words": 15,
                "added_words": 0,
                "size_band": "8–24",
                "before": "This whole paragraph of prose was removed completely by a cleanup bot.",
                "after": "",
            })
            rev_fail = json.dumps({
                "schema_version": 1,
                "source": "replay",
                "event_id": "b5-3",
                "server_name": "en.wikipedia.org",
                "title": "Rate_Limited",
                "namespace": 0,
                "timestamp": 1767276200,
                "bot": False,
                "old_revision": 6501,
                "new_revision": 6502,
                "status": "failed",
                "error": "HTTP 429",
            })

            b5_rev_df = spark_streaming.parse_revisions(
                spark.createDataFrame([(rev_long,), (rev_pure_del,), (rev_fail,)], ["value"])
            )
            spark_streaming.score_revisions(b5_rev_df, batch_id=0)

            b5_scores = []
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        b5_scores.append(json.loads(line))

            b5_fails = []
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "failed_revisions.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        b5_fails.append(json.loads(line))

            with open(os.path.join(spark_streaming.WINDOW_DIR, "latest_score_windows.json"), "r", encoding="utf-8") as f:
                score_wins = json.load(f)
        finally:
            spark_streaming.INVALID_DIR = old_invalid_dir
            spark_streaming.STAGE_COUNTS_FILE = old_stage_file
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            spark_streaming.model = old_model
            spark_streaming.model_version = old_b5_version
            spark_streaming.AI_THRESHOLD = old_threshold
            if os.path.exists(bug5_dir):
                shutil.rmtree(bug5_dir)

        long_rec = None
        del_rec = None
        for r in b5_scores:
            if r["event_id"] == "b5-1":
                long_rec = r
            elif r["event_id"] == "b5-2":
                del_rec = r

        win_75_ok = False
        win_del_ok = False
        for w in score_wins:
            if (
                w["window"]["start"] == "2026-01-01T14:00:00Z"
                and w["bot"] is False
                and w["size_band"] == "75+"
                and w["scored_count"] == 1
                and w["high_score_share"] == 1.0
            ):
                win_75_ok = True
            if (
                w["window"]["start"] == "2026-01-01T14:00:00Z"
                and w["bot"] is True
                and w["size_band"] == "8–24"
                and w["prose_count"] == 1
                and w["scored_count"] == 0
                and w["deletion_only_count"] == 1
                and w["avg_ai_score"] is None
            ):
                win_del_ok = True

        if (
            stage_row["received"] == 3
            and stage_row["valid_enwiki_edits"] == 1
            and stage_row["filtered_non_enwiki"] == 1
            and stage_row["invalid_json"] == 1
            and len(dlq_rows) == 1
            and dlq_rows[0]["error"] == "invalid JSON"
            and long_rec is not None
            and len(long_rec["after_text"]) == len(long_prose)
            and len(long_rec["after_text"]) > 2000
            and len(long_rec["after_clean_text"]) == len(long_prose)
            and long_rec["threshold"] == 0.8
            and long_rec["high_score"] is True
            and del_rec is not None
            and del_rec["deletion_only"] is True
            and del_rec["ai_score"] is None
            and del_rec["high_score"] is None
            and len(b5_fails) == 1
            and b5_fails[0]["error"] == "HTTP 429"
            and win_75_ok
            and win_del_ok
        ):
            print("PASS: stage counts separated DLQ, score windows grouped by bot+size_band, full >2000-char text kept, and pure deletions handled")
            passed += 1
        else:
            print("FAIL: Test 12 check failed")
            print("stage_row:", stage_row)
            print("dlq_rows:", dlq_rows)
            print("b5_scores:", b5_scores)
            print("b5_fails:", b5_fails)
            print("score_wins:", score_wins)
            failed += 1

        # ------------------------------------------------------------
        # TEST 13: Score windows stay provisional until the 15-min revision watermark passes
        # ------------------------------------------------------------
        print("\n=== Test 13: Score window 15-minute watermark closure ===")

        t13_dir = os.path.join(current_dir, "_tmp_test_t13")
        if os.path.exists(t13_dir):
            shutil.rmtree(t13_dir)
        os.makedirs(t13_dir, exist_ok=True)

        try:
            spark_streaming.WINDOW_DIR = t13_dir

            # Step 1: events at 14:02 and 14:10 -> watermark is 14:10 - 15m = 13:55 (< 14:05), so [14:00, 14:05) stays provisional
            sample_scores_early = [
                {
                    "event_ts": "2026-01-01T14:02:00Z",
                    "bot": False,
                    "size_band": "8–24",
                    "deletion_only": False,
                    "ai_score": 0.4,
                    "high_score": False,
                    "end_to_end_delay": None,
                },
                {
                    "event_ts": "2026-01-01T14:10:00Z",
                    "bot": False,
                    "size_band": "8–24",
                    "deletion_only": False,
                    "ai_score": 0.6,
                    "high_score": True,
                    "end_to_end_delay": None,
                },
            ]
            spark_streaming.update_score_windows(sample_scores_early)
            with open(os.path.join(t13_dir, "latest_score_windows.json"), "r", encoding="utf-8") as f:
                early_wins = json.load(f)

            # Step 2: event at 14:22 -> watermark is 14:22 - 15m = 14:07 (>= 14:05), so [14:00, 14:05) flips to closed
            sample_scores_later = sample_scores_early + [
                {
                    "event_ts": "2026-01-01T14:22:00Z",
                    "bot": False,
                    "size_band": "8–24",
                    "deletion_only": False,
                    "ai_score": 0.3,
                    "high_score": False,
                    "end_to_end_delay": None,
                },
            ]
            spark_streaming.update_score_windows(sample_scores_later)
            with open(os.path.join(t13_dir, "latest_score_windows.json"), "r", encoding="utf-8") as f:
                later_wins = json.load(f)
        finally:
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(t13_dir):
                shutil.rmtree(t13_dir)

        early_1400_status = None
        for w in early_wins:
            if w["window"]["start"] == "2026-01-01T14:00:00Z":
                early_1400_status = w["status"]

        later_statuses = {}
        for w in later_wins:
            later_statuses[w["window"]["start"]] = w["status"]

        if (
            early_1400_status == "provisional"
            and later_statuses.get("2026-01-01T14:00:00Z") == "closed"
            and later_statuses.get("2026-01-01T14:10:00Z") == "provisional"
            and later_statuses.get("2026-01-01T14:20:00Z") == "provisional"
        ):
            print("PASS: score window stayed provisional at +8 min and closed once the 15-min revision watermark passed")
            passed += 1
        else:
            print("FAIL: score window watermark closure check failed")
            print("early_wins:", early_wins)
            print("later_wins:", later_wins)
            failed += 1

        # ------------------------------------------------------------
        # TEST 14: model_version separation in latest_score_windows.json
        # ------------------------------------------------------------
        print("\n=== Test 14: model_version separation in score windows ===")

        t14_dir = os.path.join(current_dir, "_tmp_test_t14")
        if os.path.exists(t14_dir):
            shutil.rmtree(t14_dir)
        os.makedirs(t14_dir, exist_ok=True)

        try:
            spark_streaming.WINDOW_DIR = t14_dir

            mixed_version_scores = [
                {
                    "event_ts": "2026-01-01T14:02:00Z",
                    "bot": False,
                    "size_band": "8–24",
                    "model_version": "fallback-v0",
                    "deletion_only": False,
                    "ai_score": 0.2,
                    "high_score": False,
                    "end_to_end_delay": None,
                },
                {
                    "event_ts": "2026-01-01T14:02:00Z",
                    "bot": False,
                    "size_band": "8–24",
                    "model_version": "tfidf-v1",
                    "deletion_only": False,
                    "ai_score": 0.9,
                    "high_score": True,
                    "end_to_end_delay": None,
                },
            ]
            spark_streaming.update_score_windows(mixed_version_scores)
            with open(os.path.join(t14_dir, "latest_score_windows.json"), "r", encoding="utf-8") as f:
                ver_wins = json.load(f)
        finally:
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(t14_dir):
                shutil.rmtree(t14_dir)

        by_version = {}
        for w in ver_wins:
            by_version[w["model_version"]] = w

        if (
            len(ver_wins) == 2
            and "fallback-v0" in by_version
            and "tfidf-v1" in by_version
            and by_version["fallback-v0"]["scored_count"] == 1
            and by_version["fallback-v0"]["avg_ai_score"] == 0.2
            and by_version["fallback-v0"]["high_score_share"] == 0.0
            and by_version["tfidf-v1"]["scored_count"] == 1
            and by_version["tfidf-v1"]["avg_ai_score"] == 0.9
            and by_version["tfidf-v1"]["high_score_share"] == 1.0
        ):
            print("PASS: score windows kept fallback-v0 and tfidf-v1 separate without mixing or double-counting")
            passed += 1
        else:
            print("FAIL: model_version separation check failed")
            print("ver_wins:", ver_wins)
            failed += 1

        # ------------------------------------------------------------
        # TEST 15: Millisecond / overflow timestamps and revision processed_at fallback
        # ------------------------------------------------------------
        print("\n=== Test 15: Overflow timestamps and revision processed_at fallback ===")

        ms_raw_with_meta = json.dumps({
            "meta": {"id": "ms-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 901,
            "timestamp": 1767276120000,  # milliseconds instead of seconds!
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "MS Timestamp Page",
            "revision": {"old": 10, "new": 11},
        })
        overflow_raw_no_meta = json.dumps({
            "meta": {"id": "ovf-1", "dt": None},
            "id": 902,
            "timestamp": 99999999999999,  # would overflow timestamp_seconds without upper bound
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Overflow Timestamp Page",
            "revision": {"old": 10, "new": 11},
        })

        ts_raw_df = spark.createDataFrame(
            [(ms_raw_with_meta,), (overflow_raw_no_meta,)],
            ["raw_value"],
        )
        ts_raw_rows = spark_streaming.validate_raw_events(
            spark_streaming.parse_raw_events(ts_raw_df)
        ).collect()

        rev_ms_with_processed = json.dumps({
            "schema_version": 1,
            "source": "live",
            "event_id": "rev-ms-1",
            "server_name": "en.wikipedia.org",
            "title": "MS_Rev_Page",
            "namespace": 0,
            "timestamp": 1767276120000,
            "processed_at": "2026-01-01T14:05:00+00:00",
            "bot": False,
            "old_revision": 200,
            "new_revision": 201,
            "status": "fetched",
        })
        rev_overflow_no_processed = json.dumps({
            "schema_version": 1,
            "source": "live",
            "event_id": "rev-ovf-1",
            "server_name": "en.wikipedia.org",
            "title": "Overflow_Rev_Page",
            "namespace": 0,
            "timestamp": 99999999999999,
            "processed_at": None,
            "bot": True,
            "old_revision": 201,
            "new_revision": 202,
            "status": "fetched",
        })
        ts_rev_rows = spark_streaming.parse_revisions(
            spark.createDataFrame([(rev_ms_with_processed,), (rev_overflow_no_processed,)], ["value"])
        ).collect()

        if (
            ts_raw_rows[0]["error"] is None
            and spark_streaming.format_utc(ts_raw_rows[0]["event_ts"]) == "2026-01-01T14:02:00Z"
            and ts_raw_rows[1]["error"] == "missing or invalid timestamp/revision"
            and ts_raw_rows[1]["event_ts"] is None
            and spark_streaming.format_utc(ts_rev_rows[0]["event_ts"]) == "2026-01-01T14:05:00Z"
            and ts_rev_rows[1]["event_ts"] is None
        ):
            print("PASS: millisecond and overflow timestamps did not crash Spark, and processed_at fallback worked")
            passed += 1
        else:
            print("FAIL: Test 15 timestamp overflow/fallback check failed")
            print("ts_raw_rows:", ts_raw_rows)
            print("ts_rev_rows:", ts_rev_rows)
            failed += 1

        # ------------------------------------------------------------
        # TEST 16: Portable ML model, frozen threshold, wikitext cleaning, and markup-only skip
        # ------------------------------------------------------------
        print("\n=== Test 16: Portable ML wiring, wikitext cleaning, and markup-only skip ===")

        ml_test_dir = os.path.join(current_dir, "_tmp_test_ml_wiring")
        if os.path.exists(ml_test_dir):
            shutil.rmtree(ml_test_dir)
        os.makedirs(ml_test_dir, exist_ok=True)

        rev_raw_wiki = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "ml-wiki-1",
            "server_name": "en.wikipedia.org",
            "title": "Fixture_Lake",
            "namespace": 0,
            "timestamp": 1767276120,
            "bot": False,
            "user": "EditorA",
            "comment": "Clarified lead sentence",
            "old_revision": 8100,
            "new_revision": 8101,
            "status": "fetched",
            "error": None,
            "removed_words": 0,
            "added_words": 14,
            "size_band": "8–24",
            "before": "'''Fixture Lake''' is a small lake in France.",
            "after": (
                "== Geography ==\n"
                "'''Fixture Lake''' is a small [[glacial lake|mountain lake]] located in southern France.<ref>Atlas 2020</ref>{{cn}}\n"
                "[[Category:Lakes of France]]"
            ),
        })
        rev_markup_only = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "ml-markup-2",
            "server_name": "en.wikipedia.org",
            "title": "Markup_Only_Page",
            "namespace": 0,
            "timestamp": 1767276130,
            "bot": True,
            "user": "TagBot",
            "comment": "Added stub tag",
            "old_revision": 8200,
            "new_revision": 8201,
            "status": "fetched",
            "error": None,
            "removed_words": 10,
            "added_words": 0,
            "size_band": "8–24",
            "before": "Old paragraph that was removed.",
            "after": "{{stub}}\n[[Category:Lakes of France]]",
        })
        rev_too_short = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "ml-short-3",
            "server_name": "en.wikipedia.org",
            "title": "Short_After_Page",
            "namespace": 0,
            "timestamp": 1767276140,
            "bot": False,
            "old_revision": 8300,
            "new_revision": 8301,
            "status": "fetched",
            "error": None,
            "removed_words": 10,
            "added_words": 2,
            "size_band": "8–24",
            "before": "A longer original paragraph with many words.",
            "after": "Short note.",
        })

        try:
            spark_streaming.OUTPUT_DIR = os.path.join(ml_test_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(ml_test_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(ml_test_dir, "window_metrics")

            ml_rev_df = spark_streaming.parse_revisions(
                spark.createDataFrame([(rev_raw_wiki,), (rev_markup_only,), (rev_too_short,)], ["value"])
            )
            spark_streaming.score_revisions(ml_rev_df, batch_id=0)

            ml_scores = {}
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        ml_scores[rec["event_id"]] = rec

            with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
                ml_batch_metrics = json.loads(f.readline())
        finally:
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(ml_test_dir):
                shutil.rmtree(ml_test_dir)

        wiki_rec = ml_scores.get("ml-wiki-1", {})
        markup_rec = ml_scores.get("ml-markup-2", {})
        short_rec = ml_scores.get("ml-short-3", {})
        expected_frozen_thr = spark_streaming.model_metadata.get("frozen_threshold")

        if (
            spark_streaming.model is not None
            and spark_streaming.model_version == "tfidf-v1"
            and spark_streaming.AI_THRESHOLD == expected_frozen_thr
            and "[[" not in wiki_rec.get("after_clean_text", "[[")
            and "<ref" not in wiki_rec.get("after_clean_text", "<ref")
            and "Category" not in wiki_rec.get("after_clean_text", "Category")
            and wiki_rec.get("user") == "EditorA"
            and wiki_rec.get("comment") == "Clarified lead sentence"
            and wiki_rec.get("ai_score") is not None
            and wiki_rec.get("high_score") is False
            and isinstance(wiki_rec.get("explanation"), dict)
            and wiki_rec.get("oov_rate") is not None
            and markup_rec.get("skip_reason") == "no_clean_prose"
            and markup_rec.get("ai_score") is None
            and markup_rec.get("high_score") is None
            and short_rec.get("skip_reason") == "too_short_after_cleaning"
            and short_rec.get("ai_score") is None
            and ml_batch_metrics.get("unscorable_after_cleaning") == 2
            and ml_batch_metrics.get("model_version") == "tfidf-v1"
            and ml_batch_metrics.get("threshold") == expected_frozen_thr
        ):
            print(
                f"PASS: portable tfidf-v1 loaded frozen_threshold={expected_frozen_thr}, cleaned wikitext, "
                "attached explanation+oov_rate, and skipped markup-only/too-short edits"
            )
            passed += 1
        else:
            print("FAIL: Test 16 portable ML wiring / cleaning / skip check failed")
            print("  wiki_rec  :", wiki_rec)
            print("  markup_rec:", markup_rec)
            print("  short_rec :", short_rec)
            print("  metrics   :", ml_batch_metrics)
            failed += 1

        # ------------------------------------------------------------
        # TEST 17: Live drift summary (latest_drift.json) & bot anomaly flagging
        # ------------------------------------------------------------
        print("\n=== Test 17: Live drift summary and high-scoring bot anomaly alerts ===")

        drift_test_dir = os.path.join(current_dir, "_tmp_test_drift")
        if os.path.exists(drift_test_dir):
            shutil.rmtree(drift_test_dir)
        os.makedirs(drift_test_dir, exist_ok=True)

        # AI-style prose submitted by a bot account to trigger a routine-bot anomaly example
        bot_ai_style_rev = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "bot-anom-1",
            "server_name": "en.wikipedia.org",
            "title": "Alpine_Heritage",
            "namespace": 0,
            "timestamp": 1767276180,
            "bot": True,
            "user": "StyleBot",
            "comment": "Automated stylistic summary",
            "old_revision": 8400,
            "new_revision": 8401,
            "status": "fetched",
            "error": None,
            "removed_words": 10,
            "added_words": 35,
            "size_band": "25–74",
            "before": "The town sits near a lake and has an old bridge.",
            "after": (
                "Alpine Heritage stands as a notable and significant testament to the region's "
                "enduring legacy, including renowned traditions such as seasonal festivals that "
                "continue to enrich diverse communities with unique cultural milestones and "
                "lasting regional impact."
            ),
        })

        try:
            spark_streaming.OUTPUT_DIR = os.path.join(drift_test_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(drift_test_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(drift_test_dir, "window_metrics")

            drift_rev_df = spark_streaming.parse_revisions(
                spark.createDataFrame([(bot_ai_style_rev,)], ["value"])
            )
            spark_streaming.score_revisions(drift_rev_df, batch_id=0)

            with open(os.path.join(spark_streaming.WINDOW_DIR, "latest_drift.json"), "r", encoding="utf-8") as f:
                drift_doc = json.load(f)
            with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
                drift_batch_metrics = json.loads(f.readline())
        finally:
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(drift_test_dir):
                shutil.rmtree(drift_test_dir)

        bot_anoms = drift_doc.get("high_scoring_bot_anomalies", [])
        if (
            drift_doc.get("model_version") == "tfidf-v1"
            and drift_doc.get("live_scored_count") == 1
            and drift_doc.get("baseline_human_mean_score") is not None
            and drift_doc.get("baseline_oov_rate") is not None
            and drift_doc.get("high_scoring_bot_anomaly_count") == 1
            and len(bot_anoms) == 1
            and bot_anoms[0].get("user") == "StyleBot"
            and isinstance(bot_anoms[0].get("explanation"), dict)
            and drift_batch_metrics.get("bot_high_score") == 1
        ):
            print(
                f"PASS: latest_drift.json tracked live score/OOV vs baseline and flagged StyleBot anomaly "
                f"(score={bot_anoms[0]['ai_score']})"
            )
            passed += 1
        else:
            print("FAIL: Test 17 drift summary / bot anomaly check failed")
            print("  drift_doc:", drift_doc)
            print("  batch_metrics:", drift_batch_metrics)
            failed += 1

        # ------------------------------------------------------------
        # TEST 18: Low-prose batch closes score windows + legacy offset timestamp resilience
        # ------------------------------------------------------------
        print("\n=== Test 18: Low-prose batch closes score windows and legacy timestamp parsing ===")

        low_prose_dir = os.path.join(current_dir, "_tmp_test_low_prose")
        if os.path.exists(low_prose_dir):
            shutil.rmtree(low_prose_dir)
        os.makedirs(low_prose_dir, exist_ok=True)

        rev_prose_1402 = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "lp-1",
            "server_name": "en.wikipedia.org",
            "title": "Fixture_Lake",
            "namespace": 0,
            "timestamp": 1767276120,  # 14:02 UTC -> window [14:00, 14:05)
            "bot": False,
            "old_revision": 8500,
            "new_revision": 8501,
            "status": "fetched",
            "error": None,
            "removed_words": 0,
            "added_words": 12,
            "size_band": "8–24",
            "before": "The lake lies below the village.",
            "after": "The lake lies below the northern village and freezes during winter months.",
        })
        # Batch 1 has 0 usable prose diffs (size_band=None) at 14:25 UTC (> 15 min past 14:05)
        rev_non_prose_1425 = json.dumps({
            "schema_version": 1,
            "source": "replay",
            "event_id": "lp-2",
            "server_name": "en.wikipedia.org",
            "title": "Tiny_Typo_Page",
            "namespace": 0,
            "timestamp": 1767277500,  # 14:25 UTC
            "bot": True,
            "old_revision": 8600,
            "new_revision": 8601,
            "status": "fetched",
            "error": None,
            "removed_words": 1,
            "added_words": 1,
            "size_band": None,
            "before": "2020",
            "after": "2021",
        })

        try:
            spark_streaming.OUTPUT_DIR = os.path.join(low_prose_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(low_prose_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(low_prose_dir, "window_metrics")

            df_b0 = spark_streaming.parse_revisions(spark.createDataFrame([(rev_prose_1402,)], ["value"]))
            spark_streaming.score_revisions(df_b0, batch_id=0)
            with open(os.path.join(spark_streaming.WINDOW_DIR, "latest_score_windows.json"), "r", encoding="utf-8") as f:
                wins_after_b0 = json.load(f)

            df_b1 = spark_streaming.parse_revisions(spark.createDataFrame([(rev_non_prose_1425,)], ["value"]))
            spark_streaming.score_revisions(df_b1, batch_id=1)
            with open(os.path.join(spark_streaming.WINDOW_DIR, "latest_score_windows.json"), "r", encoding="utf-8") as f:
                wins_after_b1 = json.load(f)
        finally:
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(low_prose_dir):
                shutil.rmtree(low_prose_dir)

        legacy_dt = spark_streaming.parse_utc_timestamp("2026-01-01T15:00:00.000+01:00")
        bad_dt = spark_streaming.parse_utc_timestamp("NOT_A_TIMESTAMP")

        if (
            len(wins_after_b0) == 1
            and wins_after_b0[0]["status"] == "provisional"
            and wins_after_b0[0]["threshold"] == spark_streaming.AI_THRESHOLD
            and len(wins_after_b1) == 1
            and wins_after_b1[0]["status"] == "closed"
            and legacy_dt is not None
            and legacy_dt.strftime("%Y-%m-%dT%H:%M:%SZ") == "2026-01-01T14:00:00Z"
            and bad_dt is None
        ):
            print("PASS: low-prose batch closed expired score window, threshold tracked, and legacy timestamps parsed safely")
            passed += 1
        else:
            print("FAIL: Test 18 low-prose closure or timestamp parsing failed")
            print("  wins_after_b0:", wins_after_b0)
            print("  wins_after_b1:", wins_after_b1)
            failed += 1

        # ------------------------------------------------------------
        # TEST 19: Malformed REVISIONS_TOPIC DLQ and per-bot stage_counts.jsonl
        # ------------------------------------------------------------
        print("\n=== Test 19: Malformed revisions DLQ and per-bot stage counts ===")

        dlq_rev_dir = os.path.join(current_dir, "_tmp_test_rev_dlq")
        if os.path.exists(dlq_rev_dir):
            shutil.rmtree(dlq_rev_dir)
        os.makedirs(dlq_rev_dir, exist_ok=True)

        bad_rev_json = "NOT_VALID_REV_JSON"
        missing_rev_id = json.dumps({"event_id": "rev-no-id", "timestamp": 1767276120})
        missing_rev_ts = json.dumps({"event_id": "rev-no-ts", "new_revision": 999, "timestamp": 0})

        valid_bot_raw = json.dumps({
            "meta": {"id": "vb-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 301,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": True,
            "title": "Bot_Page",
            "revision": {"old": 1, "new": 2},
        })
        valid_human_raw = json.dumps({
            "meta": {"id": "vh-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 302,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Human_Page",
            "revision": {"old": 2, "new": 3},
        })
        valid_unknown_raw = json.dumps({
            "meta": {"id": "vu-1", "dt": "2026-01-01T14:02:00+00:00"},
            "id": 303,
            "timestamp": 1767276120,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": None,
            "title": "Unknown_Bot_Page",
            "revision": {"old": 3, "new": 4},
        })

        try:
            spark_streaming.INVALID_DIR = os.path.join(dlq_rev_dir, "invalid_events")
            spark_streaming.STAGE_COUNTS_FILE = os.path.join(dlq_rev_dir, "stage_counts.jsonl")

            rev_chk_df = spark_streaming.parse_revisions_checked(
                spark.createDataFrame([(bad_rev_json,), (missing_rev_id,), (missing_rev_ts,)], ["value"])
            )
            spark_streaming.save_invalid_revisions(rev_chk_df.filter(col("rev_error").isNotNull()), batch_id=0)

            bad_rev_out = []
            with open(os.path.join(spark_streaming.INVALID_DIR, "invalid_revisions_batch_0.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        bad_rev_out.append(json.loads(line))

            raw_bot_df = spark_streaming.validate_raw_events(
                spark_streaming.parse_raw_events(
                    spark.createDataFrame([(valid_bot_raw,), (valid_human_raw,), (valid_unknown_raw,)], ["raw_value"])
                )
            )
            spark_streaming.save_invalid(raw_bot_df, batch_id=0)
            with open(spark_streaming.STAGE_COUNTS_FILE, "r", encoding="utf-8") as f:
                per_bot_stage = json.loads(f.readline())
        finally:
            spark_streaming.INVALID_DIR = old_invalid_dir
            spark_streaming.STAGE_COUNTS_FILE = old_stage_file
            if os.path.exists(dlq_rev_dir):
                shutil.rmtree(dlq_rev_dir)

        rev_err_set = set(r["error"] for r in bad_rev_out)
        if (
            len(bad_rev_out) == 3
            and "invalid revision JSON" in rev_err_set
            and "missing event_id or new_revision" in rev_err_set
            and "missing or invalid revision timestamp" in rev_err_set
            and per_bot_stage.get("valid_enwiki_edits") == 3
            and per_bot_stage.get("valid_enwiki_bot") == 1
            and per_bot_stage.get("valid_enwiki_human") == 1
            and per_bot_stage.get("valid_enwiki_unknown") == 1
        ):
            print("PASS: malformed revisions routed to invalid_revisions DLQ and stage_counts broke down bot/human/unknown")
            passed += 1
        else:
            print("FAIL: Test 19 malformed revision DLQ or per-bot stage_counts failed")
            print("  bad_rev_out  :", bad_rev_out)
            print("  per_bot_stage:", per_bot_stage)
            failed += 1

        # ------------------------------------------------------------
        # TEST 20: Future-dated edits are rejected in both streams
        # ------------------------------------------------------------
        print("\n=== Test 20: Future-dated edits are rejected ===")

        in_one_hour = int(time.time()) + 3600
        future_raw = json.dumps({
            "meta": {"id": "future-1"},
            "timestamp": in_one_hour,
            "server_name": "en.wikipedia.org",
            "type": "edit",
            "namespace": 0,
            "bot": False,
            "title": "Future Page",
            "revision": {"old": 1, "new": 2},
        })
        future_rev = json.dumps({
            "event_id": "future-2",
            "new_revision": 3,
            "timestamp": in_one_hour,
        })

        future_raw_df = spark.createDataFrame([(future_raw,)], ["raw_value"])
        future_raw_row = spark_streaming.validate_raw_events(
            spark_streaming.parse_raw_events(future_raw_df)
        ).collect()[0]

        future_rev_df = spark.createDataFrame([(future_rev,)], ["value"])
        future_rev_row = spark_streaming.parse_revisions_checked(future_rev_df).collect()[0]

        if (
            future_raw_row["error"] == "missing or invalid timestamp/revision"
            and future_rev_row["rev_error"] == "missing or invalid revision timestamp"
        ):
            print("PASS: edits dated one hour ahead are rejected in both raw and revision streams")
            passed += 1
        else:
            print(
                "FAIL: Test 20 accepted a future-dated edit:",
                future_raw_row["error"],
                future_rev_row["rev_error"],
            )
            failed += 1

        # ------------------------------------------------------------
        # TEST 21: Startup guard stops early on bad Kafka, missing model, or stale output
        # ------------------------------------------------------------
        print("\n=== Test 21: Startup preflight checks (check_before_start) ===")

        old_kafka_server = spark_streaming.KAFKA_SERVER
        old_model_21 = spark_streaming.model
        old_ckpt_21 = spark_streaming.CHECKPOINT_DIR
        old_stage_21 = spark_streaming.STAGE_COUNTS_FILE
        old_metrics_21 = spark_streaming.METRICS_FILE
        old_output_dir_21 = spark_streaming.OUTPUT_DIR
        tmp_preflight_dir = os.path.join(current_dir, "_tmp_test_preflight")
        if os.path.exists(tmp_preflight_dir):
            shutil.rmtree(tmp_preflight_dir)

        kafka_err_msg = ""
        model_err_msg = ""
        output_err_msg = ""
        dummy_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # 1) Unreachable Kafka port (closed ephemeral port fails fast)
            closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            closed_sock.bind(("127.0.0.1", 0))
            closed_port = closed_sock.getsockname()[1]
            closed_sock.close()

            spark_streaming.KAFKA_SERVER = f"127.0.0.1:{closed_port}"
            try:
                spark_streaming.check_before_start()
            except SystemExit as exc:
                kafka_err_msg = str(exc)

            # Open a tiny local listening socket so check #1 passes for checks #2 and #3
            dummy_server.bind(("127.0.0.1", 0))
            dummy_server.listen(5)
            open_port = dummy_server.getsockname()[1]
            spark_streaming.KAFKA_SERVER = f"127.0.0.1:{open_port}"

            # 2) Missing Track A model
            spark_streaming.model = None
            try:
                spark_streaming.check_before_start()
            except SystemExit as exc:
                model_err_msg = str(exc)

            # 3) Existing output folder with missing checkpoint directory
            spark_streaming.model = old_model_21
            os.makedirs(tmp_preflight_dir, exist_ok=True)
            stale_stage = os.path.join(tmp_preflight_dir, "stage_counts.jsonl")
            with open(stale_stage, "w", encoding="utf-8") as f:
                f.write('{"batch_id": 0}\n')
            spark_streaming.STAGE_COUNTS_FILE = stale_stage
            spark_streaming.METRICS_FILE = os.path.join(tmp_preflight_dir, "batch_metrics.jsonl")
            spark_streaming.OUTPUT_DIR = os.path.join(tmp_preflight_dir, "scored_edits")
            spark_streaming.CHECKPOINT_DIR = os.path.join(tmp_preflight_dir, "missing_ckpt")
            try:
                spark_streaming.check_before_start()
            except SystemExit as exc:
                output_err_msg = str(exc)
        finally:
            dummy_server.close()
            spark_streaming.KAFKA_SERVER = old_kafka_server
            spark_streaming.model = old_model_21
            spark_streaming.CHECKPOINT_DIR = old_ckpt_21
            spark_streaming.STAGE_COUNTS_FILE = old_stage_21
            spark_streaming.METRICS_FILE = old_metrics_21
            spark_streaming.OUTPUT_DIR = old_output_dir_21
            if os.path.exists(tmp_preflight_dir):
                shutil.rmtree(tmp_preflight_dir)

        if (
            "Kafka is not reachable" in kafka_err_msg
            and "No Track A model" in model_err_msg
            and "already contains results" in output_err_msg
        ):
            print("PASS: startup preflight exits early for unreachable Kafka, missing model, and stale output")
            passed += 1
        else:
            print("FAIL: Test 21 preflight checks did not exit as expected")
            print("  kafka_err :", kafka_err_msg)
            print("  model_err :", model_err_msg)
            print("  output_err:", output_err_msg)
            failed += 1

        # ------------------------------------------------------------
        # TEST 22: Track A skips deletions/unchanged prose and stores ai_score_before + score_change
        # ------------------------------------------------------------
        print("\n=== Test 22: Track A skips deletions/unchanged prose and records before-score ===")

        old_prose = "The lake lies below the village and freezes over during the coldest months."
        new_prose = old_prose + " Migrating birds gather at the northern shore where the reed beds provide shelter."
        addition_rev = {
            "source": "replay",
            "event_id": "old-text-1",
            "server_name": "en.wikipedia.org",
            "title": "Fixture Lake",
            "timestamp": 1767276120,
            "bot": False,
            "old_revision": 1,
            "new_revision": 2,
            "status": "fetched",
            "removed_words": 0,
            "added_words": 13,
            "size_band": "8–24",
            "before": old_prose,
            "after": new_prose,
        }
        deletion_rev = dict(
            addition_rev,
            event_id="old-text-2",
            old_revision=2,
            new_revision=3,
            removed_words=13,
            added_words=0,
            before=new_prose,
            after=old_prose,
        )
        unchanged_rev = dict(
            addition_rev,
            event_id="old-text-3",
            old_revision=3,
            new_revision=4,
            removed_words=8,
            added_words=8,
            before=old_prose + "{{cn}}",
            after=old_prose,
        )

        old_text_dir = os.path.join(current_dir, "_tmp_test_old_text")
        if os.path.exists(old_text_dir):
            shutil.rmtree(old_text_dir)
        stored_22 = {}
        try:
            spark_streaming.OUTPUT_DIR = os.path.join(old_text_dir, "scored_edits")
            spark_streaming.METRICS_FILE = os.path.join(old_text_dir, "batch_metrics.jsonl")
            spark_streaming.WINDOW_DIR = os.path.join(old_text_dir, "window_metrics")

            edits_df = spark.createDataFrame(
                [(json.dumps(addition_rev),), (json.dumps(deletion_rev),), (json.dumps(unchanged_rev),)],
                ["value"],
            )
            spark_streaming.score_revisions(spark_streaming.parse_revisions(edits_df), batch_id=0)
            with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        stored_22[rec["new_revision"]] = rec
        finally:
            spark_streaming.OUTPUT_DIR = old_output_dir
            spark_streaming.METRICS_FILE = old_metrics_file
            spark_streaming.WINDOW_DIR = old_window_dir_global
            if os.path.exists(old_text_dir):
                shutil.rmtree(old_text_dir)

        added_rec = stored_22.get(2, {})
        removed_rec = stored_22.get(3, {})
        unchanged_rec = stored_22.get(4, {})
        if (
            removed_rec.get("ai_score") is None
            and removed_rec.get("ai_score_before") is None
            and removed_rec.get("deletion_only") is True
            and removed_rec.get("skip_reason") == "deletion_only"
            and unchanged_rec.get("ai_score") is None
            and unchanged_rec.get("skip_reason") == "unchanged_prose"
            and added_rec.get("ai_score") is not None
            and added_rec.get("ai_score_before") is not None
            and added_rec.get("score_change") == round(added_rec["ai_score"] - added_rec["ai_score_before"], 3)
        ):
            print(
                f"PASS: deletion/unchanged skipped; addition scored after={added_rec['ai_score']}, "
                f"before={added_rec['ai_score_before']}, change={added_rec['score_change']}"
            )
            passed += 1
        else:
            print("FAIL: Test 22 check failed:", added_rec, removed_rec, unchanged_rec)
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
