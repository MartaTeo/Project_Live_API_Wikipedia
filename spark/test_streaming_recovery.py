"""
Real Spark Structured Streaming tests (no Docker or Kafka needed).
Uses spark.readStream.text() with trigger(availableNow=True) to verify:
  1. Watermark late-event handling (1-min late kept, 5-min late dropped)
  2. Cross-batch deduplication (dropDuplicatesWithinWatermark)
  3. 2-minute session window closing and emitting after watermark passes session.end
  4. Checkpoint stop-and-restart recovery without double-counting old files

Run from the repo root:
    python3 spark/test_streaming_recovery.py
"""

import json
import os
import shutil
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, max as spark_max, session_window, when, window

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import spark_streaming


def make_raw_edit(event_id, unix_ts, title, bot=False, comment="", old_rev=10, new_rev=11, old_len=100, new_len=150):
    return json.dumps({
        "meta": {"id": event_id, "dt": "2026-01-01T14:00:00+00:00"},
        "id": new_rev,
        "timestamp": unix_ts,
        "server_name": "en.wikipedia.org",
        "wiki": "enwiki",
        "type": "edit",
        "namespace": 0,
        "bot": bot,
        "title": title,
        "user": "TestUser",
        "comment": comment,
        "revision": {"old": old_rev, "new": new_rev},
        "length": {"old": old_len, "new": new_len},
    })


def make_revision(event_id, unix_ts, title, bot, old_rev, new_rev, after_text):
    return json.dumps({
        "schema_version": 1,
        "source": "replay",
        "event_id": event_id,
        "server_name": "en.wikipedia.org",
        "title": title,
        "namespace": 0,
        "timestamp": unix_ts,
        "bot": bot,
        "old_revision": old_rev,
        "new_revision": new_rev,
        "status": "fetched",
        "error": None,
        "removed_words": 0,
        "added_words": 12,
        "size_band": "8–24",
        "before": "The lake lies below the village.",
        "after": after_text,
    })


def write_batch_file(folder, filename, lines):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def run_raw_streams_once(spark, input_dir, ckpt_win, ckpt_sess):
    """Run one availableNow streaming pass for tumbling + session windows from the saved checkpoints."""
    raw_df = spark.readStream.text(input_dir).select(col("value").alias("raw_value"))
    parsed_df = spark_streaming.parse_raw_events(raw_df)
    checked_df = spark_streaming.validate_raw_events(parsed_df)

    valid_df = (
        checked_df
        .filter(col("error").isNull())
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicatesWithinWatermark(["event_id"])
    )

    windows_df = (
        valid_df
        .groupBy(window(col("event_ts"), "5 minutes"), col("bot"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
            spark_max("event_ts").alias("last_event_ts"),
        )
    )

    sessions_df = (
        valid_df
        .groupBy(session_window(col("event_ts"), "2 minutes"), col("title"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("bot") == True, 1)).alias("bot_edits"),
            count(when(col("bot") == False, 1)).alias("human_edits"),
            count(when(col("bot").isNull(), 1)).alias("unknown_bot_edits"),
        )
    )

    q_win = (
        windows_df.writeStream
        .outputMode("update")
        .trigger(availableNow=True)
        .foreachBatch(spark_streaming.save_windows)
        .option("checkpointLocation", ckpt_win)
        .queryName("windows")
        .start()
    )
    q_win.awaitTermination()

    q_sess = (
        sessions_df.writeStream
        .outputMode("append")
        .trigger(availableNow=True)
        .foreachBatch(spark_streaming.save_sessions)
        .option("checkpointLocation", ckpt_sess)
        .queryName("sessions")
        .start()
    )
    q_sess.awaitTermination()


def run_revision_stream_once(spark, input_dir, ckpt_rev):
    """Run one availableNow streaming pass for revisions from the saved checkpoint."""
    rev_raw_df = spark.readStream.text(input_dir)
    rev_df = (
        spark_streaming.parse_revisions(rev_raw_df)
        .filter(col("event_ts").isNotNull())
        .withWatermark("event_ts", spark_streaming.REVISIONS_WATERMARK)
        .dropDuplicatesWithinWatermark(["event_id", "new_revision"])
    )

    q_rev = (
        rev_df.writeStream
        .trigger(availableNow=True)
        .foreachBatch(spark_streaming.score_revisions)
        .option("checkpointLocation", ckpt_rev)
        .queryName("scored")
        .start()
    )
    q_rev.awaitTermination()


def main():
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("TestStreamingRecovery")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    progress_listener = spark_streaming.ProgressLog()
    spark.streams.addListener(progress_listener)

    passed = 0
    failed = 0

    tmp_root = os.path.join(current_dir, "_tmp_streaming_test")
    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root)

    old_window_dir = spark_streaming.WINDOW_DIR
    old_output_dir = spark_streaming.OUTPUT_DIR
    old_metrics_file = spark_streaming.METRICS_FILE
    old_progress_file = spark_streaming.PROGRESS_FILE
    spark_streaming.PROGRESS_FILE = os.path.join(tmp_root, "query_progress.jsonl")

    try:
        # ------------------------------------------------------------
        # TEST 1: Real streaming watermark, late-event drop, dedup, session close
        # ------------------------------------------------------------
        print("\n=== Streaming Test 1: Watermark late-event drop, cross-batch dedup, and session close ===")

        raw_in = os.path.join(tmp_root, "raw_in")
        ckpt_win = os.path.join(tmp_root, "ckpt_win")
        ckpt_sess = os.path.join(tmp_root, "ckpt_sess")
        spark_streaming.WINDOW_DIR = os.path.join(tmp_root, "window_metrics")

        # Batch 1: 14:02:00 UTC + 14:02:30 UTC on Fixture Lake -> session [14:02:00, 14:04:30)
        # Watermark after batch 1 = 14:02:30 - 2 min = 14:00:30 UTC
        write_batch_file(raw_in, "batch_1.jsonl", [
            make_raw_edit("s-1", 1767276120, "Fixture Lake", bot=False, old_rev=10, new_rev=11),
            make_raw_edit("s-2", 1767276150, "Fixture_Lake", bot=True, old_rev=11, new_rev=12),
        ])
        run_raw_streams_once(spark, raw_in, ckpt_win, ckpt_sess)

        # Batch 2:
        # - Duplicate of s-1 (14:02:00) -> MUST be dropped by dropDuplicatesWithinWatermark
        # - Slightly late edit at 14:01:00 (> 14:00:30 watermark) -> MUST be KEPT
        # - Very late edit at 13:57:00 (< 14:00:30 watermark) -> MUST be DROPPED
        write_batch_file(raw_in, "batch_2.jsonl", [
            make_raw_edit("s-1", 1767276120, "Fixture Lake", bot=False, old_rev=10, new_rev=11),
            make_raw_edit("s-3", 1767276060, "Late OK Page", bot=False, comment="translated from French", old_rev=20, new_rev=21),
            make_raw_edit("s-4", 1767275820, "Too Late Page", bot=False, old_rev=30, new_rev=31),
        ])
        run_raw_streams_once(spark, raw_in, ckpt_win, ckpt_sess)

        # Batch 3: future edit at 14:07:00 UTC -> watermark advances to 14:05:00 UTC (> 14:04:30 session.end!)
        write_batch_file(raw_in, "batch_3.jsonl", [
            make_raw_edit("s-5", 1767276420, "Close Session Page", bot=False, old_rev=40, new_rev=41),
        ])
        run_raw_streams_once(spark, raw_in, ckpt_win, ckpt_sess)

        # Batch 4: tiny follow-up at 14:07:10 UTC so append-mode session query runs post-watermark and emits
        write_batch_file(raw_in, "batch_4.jsonl", [
            make_raw_edit("s-6", 1767276430, "Close Session Page", bot=False, old_rev=41, new_rev=42),
        ])
        run_raw_streams_once(spark, raw_in, ckpt_win, ckpt_sess)

        with open(os.path.join(spark_streaming.WINDOW_DIR, "latest_windows.json"), "r", encoding="utf-8") as f:
            win_rows = json.load(f)

        sessions_path = os.path.join(spark_streaming.WINDOW_DIR, "latest_sessions.json")
        if os.path.exists(sessions_path):
            with open(sessions_path, "r", encoding="utf-8") as f:
                sess_rows = json.load(f)
        else:
            sess_rows = []

        # Verify:
        # 1. No [13:55, 14:00) window (very-late 13:57 event was dropped!)
        # 2. [14:00, 14:05) bot=False has edit_count=2 (s-1 once + s-3 kept, duplicate dropped), translation_edits=1, status=closed
        # 3. [14:05, 14:10) bot=False has edit_count=2 (s-5 + s-6), status=provisional
        # 4. Session [14:02:00, 14:04:30) for "Fixture Lake" closed and emitted with 2 edits (1 bot, 1 human)
        found_too_late_window = False
        human_1400_ok = False
        human_1405_ok = False
        for rec in win_rows:
            start = rec["window"]["start"]
            if start == "2026-01-01T13:55:00Z":
                found_too_late_window = True
            if (
                start == "2026-01-01T14:00:00Z"
                and rec["bot"] is False
                and rec["edit_count"] == 2
                and rec["translation_edits"] == 1
                and rec["status"] == "closed"
            ):
                human_1400_ok = True
            if (
                start == "2026-01-01T14:05:00Z"
                and rec["bot"] is False
                and rec["edit_count"] == 2
                and rec["status"] == "provisional"
            ):
                human_1405_ok = True

        session_ok = (
            len(sess_rows) == 1
            and sess_rows[0]["title"] == "Fixture Lake"
            and sess_rows[0]["session_window"]["start"] == "2026-01-01T14:02:00Z"
            and sess_rows[0]["session_window"]["end"] == "2026-01-01T14:04:30Z"
            and sess_rows[0]["edit_count"] == 2
            and sess_rows[0]["bot_edits"] == 1
            and sess_rows[0]["human_edits"] == 1
            and sess_rows[0]["status"] == "closed"
        )

        if not found_too_late_window and human_1400_ok and human_1405_ok and session_ok:
            print("PASS: watermark dropped 5-min-late event, kept 1-min-late event, dropped duplicate, and closed session burst")
            passed += 1
        else:
            print("FAIL: streaming watermark/session assertions failed")
            print("win_rows:", win_rows)
            print("sess_rows:", sess_rows)
            failed += 1

        # ------------------------------------------------------------
        # TEST 2: Checkpoint stop-and-restart recovery (no reprocessing)
        # ------------------------------------------------------------
        print("\n=== Streaming Test 2: Checkpoint stop-and-restart recovery ===")

        rev_in = os.path.join(tmp_root, "rev_in")
        ckpt_rev = os.path.join(tmp_root, "ckpt_rev")
        spark_streaming.OUTPUT_DIR = os.path.join(tmp_root, "scored_edits")
        spark_streaming.METRICS_FILE = os.path.join(tmp_root, "batch_metrics.jsonl")

        # Run 1: process first file, then stop
        write_batch_file(rev_in, "rev_1.jsonl", [
            make_revision(
                "r-1", 1767276120, "Fixture_Lake", False, 7001, 7002,
                "The lake lies below the village. Migrating birds gather near the shore.",
            ),
        ])
        run_revision_stream_once(spark, rev_in, ckpt_rev)

        # Run 2: restart from the SAME checkpoint with no new files -> should NOT reprocess rev_1
        run_revision_stream_once(spark, rev_in, ckpt_rev)

        metrics_after_restart = []
        with open(spark_streaming.METRICS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    metrics_after_restart.append(json.loads(line))

        # Run 3: add one new file and restart from the SAME checkpoint -> should process ONLY rev_2
        write_batch_file(rev_in, "rev_2.jsonl", [
            make_revision(
                "r-2", 1767276180, "Fixture_Lake", True, 7002, 7003,
                "The lake lies below the village and freezes over during winter months.",
            ),
        ])
        run_revision_stream_once(spark, rev_in, ckpt_rev)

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

        if (
            len(metrics_after_restart) == 1
            and len(final_metrics) == 2
            and final_metrics[0]["attempted"] == 1
            and final_metrics[1]["attempted"] == 1
            and len(final_scores) == 2
            and final_scores[0]["new_revision"] == 7002
            and final_scores[1]["new_revision"] == 7003
        ):
            print("PASS: checkpoint restart resumed cleanly without reprocessing old files or double-counting")
            passed += 1
        else:
            print("FAIL: checkpoint restart recovery mismatch")
            print("metrics_after_restart:", metrics_after_restart)
            print("final_metrics:", final_metrics)
            print("final_scores:", final_scores)
            failed += 1

        # ------------------------------------------------------------
        # TEST 3: 5-minute-late revision survives the 15-minute revision watermark
        # ------------------------------------------------------------
        print("\n=== Streaming Test 3: 5-min-late revision survives 15-min revision watermark ===")

        late_rev_in = os.path.join(tmp_root, "late_rev_in")
        late_ckpt_rev = os.path.join(tmp_root, "late_ckpt_rev")
        spark_streaming.OUTPUT_DIR = os.path.join(tmp_root, "late_scored_edits")
        spark_streaming.METRICS_FILE = os.path.join(tmp_root, "late_batch_metrics.jsonl")
        spark_streaming.WINDOW_DIR = os.path.join(tmp_root, "late_window_metrics")

        # Batch 1: revision at 14:10:00 UTC -> 15-min watermark moves to 13:55:00 UTC
        write_batch_file(late_rev_in, "rev_a.jsonl", [
            make_revision(
                "lr-1", 1767276600, "Recent_Article", False, 8000, 8001,
                "A fresh prose edit arrives first and sets the revision watermark.",
            ),
        ])
        run_revision_stream_once(spark, late_rev_in, late_ckpt_rev)

        # Batch 2: revision at 14:05:00 UTC (5 min late, simulating MediaWiki 120s backoff) -> MUST be kept!
        write_batch_file(late_rev_in, "rev_b.jsonl", [
            make_revision(
                "lr-2", 1767276300, "Delayed_Article", True, 8001, 8002,
                "A delayed revision arrives five minutes later and survives the 15-minute watermark.",
            ),
        ])
        run_revision_stream_once(spark, late_rev_in, late_ckpt_rev)

        late_scores = []
        with open(os.path.join(spark_streaming.OUTPUT_DIR, "scores.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    late_scores.append(json.loads(line))

        with open(os.path.join(spark_streaming.WINDOW_DIR, "latest_score_windows.json"), "r", encoding="utf-8") as f:
            raw_json_text = f.read()

        late_rev_ids = []
        for s in late_scores:
            late_rev_ids.append(s["new_revision"])

        if (
            len(late_scores) == 2
            and 8001 in late_rev_ids
            and 8002 in late_rev_ids
            and "8–24" in raw_json_text
            and "\\u2013" not in raw_json_text
        ):
            print("PASS: 5-min-late revision survived the 15-min revision watermark and JSON kept clean UTF-8 size_band")
            passed += 1
        else:
            print("FAIL: 15-min revision watermark or UTF-8 JSON check failed")
            print("late_scores:", late_scores)
            print("raw_json_text:", raw_json_text)
            failed += 1

        # ------------------------------------------------------------
        # TEST 4: ProgressLog records dropped late rows, duplicates, and batch duration
        # ------------------------------------------------------------
        print("\n=== Streaming Test 4: ProgressLog query_progress.jsonl telemetry ===")

        progress_rows = []
        if os.path.exists(spark_streaming.PROGRESS_FILE):
            with open(spark_streaming.PROGRESS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        progress_rows.append(json.loads(line))

        win_prog = [r for r in progress_rows if r.get("query") == "windows"]
        sess_prog = [r for r in progress_rows if r.get("query") == "sessions"]
        scored_prog = [r for r in progress_rows if r.get("query") == "scored"]
        win_late_total = sum(r.get("late_rows_dropped", 0) for r in win_prog)
        win_dup_total = sum(r.get("duplicates_dropped", 0) for r in win_prog)
        win_input_total = sum(r.get("input_rows", 0) for r in win_prog)
        has_batch_ms = any(r.get("batch_ms") is not None for r in win_prog)

        if (
            len(win_prog) > 0
            and len(sess_prog) > 0
            and len(scored_prog) > 0
            and win_input_total >= 6
            and win_late_total >= 1
            and win_dup_total >= 1
            and has_batch_ms
        ):
            print(
                f"PASS: query_progress.jsonl recorded windows/sessions/scored "
                f"(windows: input={win_input_total}, late_dropped={win_late_total}, dups_dropped={win_dup_total})"
            )
            passed += 1
        else:
            print("FAIL: ProgressLog did not record expected query_progress.jsonl metrics")
            print("  win_prog:", win_prog)
            failed += 1

        print(f"\nDone: {passed} passed, {failed} failed.")
        if failed > 0:
            sys.exit(1)

    finally:
        spark.streams.removeListener(progress_listener)
        spark_streaming.WINDOW_DIR = old_window_dir
        spark_streaming.OUTPUT_DIR = old_output_dir
        spark_streaming.METRICS_FILE = old_metrics_file
        spark_streaming.PROGRESS_FILE = old_progress_file
        if os.path.exists(tmp_root):
            shutil.rmtree(tmp_root)
        spark.stop()


if __name__ == "__main__":
    main()
