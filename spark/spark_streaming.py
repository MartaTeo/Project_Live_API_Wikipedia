import json
import os
import signal
import socket
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
import pyspark
from pyspark.sql import SparkSession
from pyspark.sql.streaming import StreamingQueryListener
from pyspark.sql.functions import (
    avg,
    coalesce,
    col,
    concat,
    count,
    current_timestamp,
    expr,
    from_json,
    get_json_object,
    lit,
    lower,
    max as spark_max,
    regexp_replace,
    session_window,
    sha2,
    timestamp_seconds,
    trim,
    when,
    window,
)

# Let Python find spark_schema.py and ml/ helpers whether run from repo root, spark/, or spark-submit
current_dir = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(current_dir)
ml_dir = os.path.join(REPO_ROOT, "ml")
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if ml_dir not in sys.path:
    sys.path.insert(0, ml_dir)

from preprocessing import clean_wikitext, count_prose_words
from scorer import PortableTextDetector, load_detector
from spark_schema import EVENT_SCHEMA, REVISION_SCHEMA

# Match Marta's Kafka handoff settings in kafka/README.md
# (can be overridden with env vars to test replay topics with separate checkpoints)
KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP") or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:19092")
RAW_TOPIC = os.getenv("RAW_TOPIC", "wiki.recentchange.raw.v1")
REVISIONS_TOPIC = os.getenv("REVISIONS_TOPIC", "wiki.recentchange.revisions.v1")
STARTING_OFFSETS = os.getenv("STARTING_OFFSETS", "latest")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "checkpoints")
OUTPUT_BASE = os.getenv("OUTPUT_BASE", "output")

PORTABLE_MODEL_PATH = os.getenv("PORTABLE_MODEL_PATH", os.path.join(REPO_ROOT, "ml", "ai_detector_portable.json.gz"))
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(REPO_ROOT, "ml", "ai_detector.joblib"))
METADATA_PATH = os.getenv("METADATA_PATH", os.path.join(REPO_ROOT, "ml", "model_metadata.json"))
MIN_SCORABLE_WORDS = int(os.getenv("MIN_SCORABLE_WORDS", "5"))
WATERMARK_MINUTES = 2
REVISIONS_WATERMARK_MINUTES = int(os.getenv("REVISIONS_WATERMARK_MINUTES", "15"))
REVISIONS_WATERMARK = f"{REVISIONS_WATERMARK_MINUTES} minutes"
MAX_OFFSETS_PER_TRIGGER = os.getenv("MAX_OFFSETS_PER_TRIGGER", "5000")
MAX_UNIX_TIMESTAMP = 4102444800  # 2100-01-01 UTC (blocks millisecond or corrupt timestamps)

OUTPUT_DIR = os.path.join(OUTPUT_BASE, "scored_edits")
INVALID_DIR = os.path.join(OUTPUT_BASE, "invalid_events")
WINDOW_DIR = os.path.join(OUTPUT_BASE, "window_metrics")
METRICS_FILE = os.path.join(OUTPUT_BASE, "batch_metrics.jsonl")
STAGE_COUNTS_FILE = os.path.join(OUTPUT_BASE, "stage_counts.jsonl")
PROGRESS_FILE = os.path.join(OUTPUT_BASE, "query_progress.jsonl")
_PROGRESS_LOCK = threading.Lock()

# Pick the Kafka connector jar that matches the installed PySpark version (3.5.x or 4.x)
spark_version = pyspark.__version__
if spark_version.startswith("4."):
    scala_version = "2.13"
else:
    scala_version = "2.12"
KAFKA_PACKAGE = os.getenv(
    "KAFKA_PACKAGE",
    f"org.apache.spark:spark-sql-kafka-0-10_{scala_version}:{spark_version}",
)


def load_model():
    """Load the portable pure-Python model (or joblib fallback) and frozen threshold safely."""
    detector, version, meta_threshold, meta = load_detector(
        portable_path=PORTABLE_MODEL_PATH,
        joblib_path=MODEL_PATH,
        metadata_path=METADATA_PATH,
    )
    env_threshold = os.getenv("AI_THRESHOLD")
    if env_threshold is not None and env_threshold.strip() != "":
        active_threshold = float(env_threshold)
    else:
        active_threshold = float(meta_threshold)
    return detector, version, active_threshold, meta


# Defensive load: uses pure-Python portable weights first, never crashes if joblib/sklearn is absent
model, model_version, AI_THRESHOLD, model_metadata = load_model()


def predict_ai_scores(texts):
    """Score a batch of cleaned prose strings in one vectorized pass."""
    if len(texts) == 0:
        return []

    if isinstance(model, PortableTextDetector):
        return model.predict_scores(texts)

    if model is not None:
        probs = model.predict_proba(texts)
        scores = []
        for row in probs:
            scores.append(float(row[1]))
        return scores

    # Simple placeholder score when no trained ML model is present
    scores = []
    for text in texts:
        word_count = len((text or "").split())
        score = 0.15 + 0.01 * min(word_count, 80)
        scores.append(round(min(0.95, score), 3))
    return scores


def predict_ai_score(text):
    """Score a single cleaned prose string."""
    return predict_ai_scores([text])[0]


def explain_clean_text(text, top_k=5):
    """Return top AI-leaning and human-leaning terms for one cleaned prose edit."""
    if not text or model is None:
        return None

    if isinstance(model, PortableTextDetector):
        return model.explain(text, top_k=top_k)

    # Support scikit-learn Pipeline fallback as well
    if hasattr(model, "named_steps") and "tfidf" in model.named_steps and "clf" in model.named_steps:
        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["clf"]
        feature_names = vectorizer.get_feature_names_out()
        coefs = classifier.coef_[0]
        vec = vectorizer.transform([text])

        ai_terms = []
        human_terms = []
        for idx, tfidf_val in zip(vec.indices, vec.data):
            contrib = float(tfidf_val * coefs[idx])
            term = str(feature_names[idx])
            if contrib > 0:
                ai_terms.append((term, round(contrib, 4)))
            elif contrib < 0:
                human_terms.append((term, round(contrib, 4)))

        ai_terms.sort(key=lambda item: item[1], reverse=True)
        human_terms.sort(key=lambda item: item[1])
        return {
            "ai_leaning_terms": ai_terms[:top_k],
            "human_leaning_terms": human_terms[:top_k],
        }

    return None


def compute_clean_oov(text):
    """Return exact TF-IDF out-of-vocabulary word rate for one cleaned prose edit."""
    if not text or model is None:
        return None

    if isinstance(model, PortableTextDetector):
        return model.compute_oov_rate(text)

    if hasattr(model, "named_steps") and "tfidf" in model.named_steps:
        vectorizer = model.named_steps["tfidf"]
        vocab = vectorizer.vocabulary_
        preprocess = vectorizer.build_preprocessor()
        tokenize = vectorizer.build_tokenizer()
        tokens = tokenize(preprocess(text))
        if len(tokens) == 0:
            return None
        oov = 0
        for tok in tokens:
            if tok not in vocab:
                oov += 1
        return round(oov / len(tokens), 4)

    return None


def not_in_future(event_ts):
    """Turn timestamps more than one minute ahead of now into NULL so future edits are rejected.

    Spark's watermark follows the newest event time, so one far-future edit (e.g. year 2099)
    would jump the watermark forward and cause every real edit after it to be dropped as late.
    """
    return when(event_ts <= current_timestamp() + expr("INTERVAL 1 MINUTE"), event_ts)


def parse_raw_events(raw_df):
    """Parse raw JSON strings from Kafka and clean event_id, event_ts, and title step by step."""
    json_df = raw_df.withColumn("data", from_json(col("raw_value"), EVENT_SCHEMA))

    # Step 1: Pull out the fields we need from the JSON struct
    parsed_df = json_df.select(
        col("raw_value"),
        col("data"),
        col("data.meta.id").alias("meta_id"),
        col("data.meta.dt").alias("meta_dt"),
        col("data.id").alias("wiki_id"),
        col("data.timestamp").alias("raw_timestamp"),
        col("data.server_name").alias("server_name"),
        col("data.type").alias("event_type"),
        col("data.namespace").alias("namespace"),
        col("data.bot").alias("bot"),
        col("data.title").alias("raw_title"),
        col("data.comment").alias("comment"),
        col("data.revision.old").alias("rev_old"),
        col("data.revision.new").alias("rev_new"),
        (col("data.length.new") - col("data.length.old")).alias("byte_delta"),
    )

    # Step 2: Build event_id matching kafka/pipeline.py (meta.id -> "server_name:id" -> sha256)
    fallback_id = concat(col("server_name"), lit(":"), col("wiki_id"))
    hash_id = sha2(col("raw_value"), 256)
    parsed_df = parsed_df.withColumn(
        "event_id",
        when((col("meta_id").isNotNull()) & (col("meta_id") != ""), col("meta_id"))
        .when(fallback_id.isNotNull(), fallback_id)
        .otherwise(hash_id),
    )

    # Step 3: Build event_ts from valid Unix seconds (0 < ts < year 2100), fallback to meta.dt
    unix_ts = when(
        (col("raw_timestamp") > 0) & (col("raw_timestamp") < MAX_UNIX_TIMESTAMP),
        timestamp_seconds(col("raw_timestamp")),
    )
    parsed_df = parsed_df.withColumn(
        "event_ts",
        not_in_future(coalesce(unix_ts, col("meta_dt").cast("timestamp"))),
    )

    # Step 4: Normalize the article title ("Fixture_Lake" -> "Fixture Lake")
    # If the title is missing or blank, fall back to event_id so unrelated records do not mix
    parsed_df = parsed_df.withColumn("title", regexp_replace(col("raw_title"), "_", " "))
    parsed_df = parsed_df.withColumn("title", regexp_replace(col("title"), r"\s+", " "))
    parsed_df = parsed_df.withColumn("title", trim(col("title")))
    parsed_df = parsed_df.withColumn(
        "title",
        when((col("title").isNull()) | (col("title") == ""), col("event_id")).otherwise(col("title")),
    )

    # Step 5: Flag edits whose edit comment mentions a translation
    parsed_df = parsed_df.withColumn(
        "is_translation",
        when(lower(col("comment")).contains("translat"), True).otherwise(False),
    )

    return parsed_df


def validate_raw_events(parsed_df):
    """Tag rejected/non-article events with an error reason; keep valid enwiki article edits."""
    checked_df = parsed_df.withColumn(
        "error",
        when(col("data").isNull() | get_json_object(col("raw_value"), "$").isNull(), "invalid JSON")
        .when(col("server_name").isNull(), "missing server_name")
        .when(
            (col("server_name") != "en.wikipedia.org")
            | col("event_type").isNull()
            | (col("event_type") != "edit")
            | col("namespace").isNull()
            | (col("namespace") != 0),
            "not enwiki article edit",
        )
        .when(
            col("event_id").isNull()
            | col("event_ts").isNull()
            | col("rev_old").isNull()
            | col("rev_new").isNull()
            | (col("rev_old") <= 0)
            | (col("rev_new") <= 0)
            | (col("rev_old") == col("rev_new")),
            "missing or invalid timestamp/revision",
        )
        .otherwise(None),
    )
    return checked_df


def parse_revisions_checked(rev_raw_df):
    """Parse pre-fetched diff messages from Marta's revisions topic and tag malformed rows."""
    raw_str_df = rev_raw_df.select(col("value").cast("string").alias("raw_rev_value"))
    json_df = raw_str_df.withColumn("r", from_json(col("raw_rev_value"), REVISION_SCHEMA))

    rev_unix_ts = when(
        (col("r.timestamp") > 0) & (col("r.timestamp") < MAX_UNIX_TIMESTAMP),
        timestamp_seconds(col("r.timestamp")),
    )

    revisions_df = json_df.select(
        col("raw_rev_value"),
        col("r"),
        col("r.source").alias("source"),
        col("r.event_id").alias("event_id"),
        col("r.server_name").alias("server_name"),
        col("r.title").alias("raw_title"),
        not_in_future(coalesce(rev_unix_ts, col("r.processed_at").cast("timestamp"))).alias("event_ts"),
        col("r.bot").alias("bot"),
        col("r.user").alias("user"),
        col("r.comment").alias("comment"),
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

    # Normalize title here too so "Fixture_Lake" becomes "Fixture Lake" everywhere
    revisions_df = revisions_df.withColumn("title", regexp_replace(col("raw_title"), "_", " "))
    revisions_df = revisions_df.withColumn("title", regexp_replace(col("title"), r"\s+", " "))
    revisions_df = revisions_df.withColumn("title", trim(col("title")))
    revisions_df = revisions_df.withColumn(
        "title",
        when((col("title").isNull()) | (col("title") == ""), col("event_id")).otherwise(col("title")),
    )

    # Tag malformed revision rows explicitly instead of silently dropping them
    revisions_df = revisions_df.withColumn(
        "rev_error",
        when(col("r").isNull() | get_json_object(col("raw_rev_value"), "$").isNull(), "invalid revision JSON")
        .when(col("event_id").isNull() | col("new_revision").isNull(), "missing event_id or new_revision")
        .when(col("event_ts").isNull(), "missing or invalid revision timestamp")
        .otherwise(None),
    )

    return revisions_df.drop("r")


def parse_revisions(rev_raw_df):
    """Return parsed revision rows with valid event_id and new_revision (keeps event_ts=None inspectable)."""
    return (
        parse_revisions_checked(rev_raw_df)
        .filter(col("event_id").isNotNull() & col("new_revision").isNotNull())
        .drop("raw_rev_value", "rev_error")
    )


def save_invalid_revisions(batch_df, batch_id):
    """Save genuinely malformed messages from REVISIONS_TOPIC to invalid_events/."""
    bad_rows = batch_df.select("raw_rev_value", "event_id", "new_revision", "rev_error").collect()
    if len(bad_rows) == 0:
        return

    os.makedirs(INVALID_DIR, exist_ok=True)
    records = []
    for row in bad_rows:
        records.append({
            "batch_id": batch_id,
            "topic": REVISIONS_TOPIC,
            "event_id": row["event_id"],
            "new_revision": row["new_revision"],
            "error": row["rev_error"],
            "raw_value": (row["raw_rev_value"] or "")[:500],
        })

    out_path = os.path.join(INVALID_DIR, f"invalid_revisions_batch_{batch_id}.jsonl")
    write_jsonl_atomic(out_path, records)
    print(f"Malformed revisions (batch {batch_id}): {len(records)} rows -> {out_path}")


def format_utc(dt):
    if dt is None:
        return None
    return datetime.fromtimestamp(dt.timestamp(), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_timestamp(ts_str):
    """Parse a UTC 'Z' or ISO offset timestamp string safely; return None if malformed."""
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        normalized = ts_str.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def write_json_atomic(path, data):
    # Write to a .tmp file first, then swap into place so Streamlit never reads a half-written file
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def write_jsonl_atomic(path, items):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def save_invalid(batch_df, batch_id):
    # Step 1: Count every event by (error, bot) in Spark (tiny summary, never collects 90% of Wikimedia)
    counts_rows = batch_df.groupBy("error", "bot").count().collect()
    if len(counts_rows) == 0:
        return

    received = 0
    valid_enwiki_edits = 0
    valid_enwiki_bot = 0
    valid_enwiki_human = 0
    valid_enwiki_unknown = 0
    filtered_non_enwiki = 0
    invalid_json = 0
    missing_server_name = 0
    bad_timestamp_or_revision = 0

    for row in counts_rows:
        err = row["error"]
        is_bot = row["bot"]
        cnt = int(row["count"])
        received += cnt
        if err is None:
            valid_enwiki_edits += cnt
            if is_bot is True:
                valid_enwiki_bot += cnt
            elif is_bot is False:
                valid_enwiki_human += cnt
            else:
                valid_enwiki_unknown += cnt
        elif err == "not enwiki article edit":
            filtered_non_enwiki += cnt
        elif err == "invalid JSON":
            invalid_json += cnt
        elif err == "missing server_name":
            missing_server_name += cnt
        else:
            bad_timestamp_or_revision += cnt

    invalid_total = invalid_json + missing_server_name + bad_timestamp_or_revision

    stage_folder = os.path.dirname(STAGE_COUNTS_FILE)
    if stage_folder:
        os.makedirs(stage_folder, exist_ok=True)

    # Upsert stage reconciliation counts by batch_id so crash/retry never duplicates lines
    stages_by_id = {}
    if os.path.exists(STAGE_COUNTS_FILE):
        with open(STAGE_COUNTS_FILE, "r", encoding="utf-8") as sf:
            for line in sf:
                line = line.strip()
                if not line:
                    continue
                old_stage = json.loads(line)
                stages_by_id[old_stage["batch_id"]] = old_stage

    stages_by_id[batch_id] = {
        "batch_id": batch_id,
        "received": received,
        "valid_enwiki_edits": valid_enwiki_edits,
        "valid_enwiki_bot": valid_enwiki_bot,
        "valid_enwiki_human": valid_enwiki_human,
        "valid_enwiki_unknown": valid_enwiki_unknown,
        "filtered_non_enwiki": filtered_non_enwiki,
        "invalid_json": invalid_json,
        "missing_server_name": missing_server_name,
        "bad_timestamp_or_revision": bad_timestamp_or_revision,
        "invalid_total": invalid_total,
    }
    all_stages = []
    for key in sorted(stages_by_id.keys()):
        all_stages.append(stages_by_id[key])
    write_jsonl_atomic(STAGE_COUNTS_FILE, all_stages)

    # Step 2: Only save genuinely malformed/broken records to invalid_events/ (keep normal traffic out of DLQ)
    if invalid_total > 0:
        bad_rows = (
            batch_df
            .filter(col("error").isNotNull() & (col("error") != "not enwiki article edit"))
            .select("raw_value", "error")
            .collect()
        )
        os.makedirs(INVALID_DIR, exist_ok=True)
        items = []
        for row in bad_rows:
            items.append({
                "raw_value": row["raw_value"],
                "error": row["error"],
            })
        out_path = os.path.join(INVALID_DIR, f"invalid_batch_{batch_id}.jsonl")
        write_jsonl_atomic(out_path, items)
        print(
            f"Stage counts (batch {batch_id}): received={received}, valid={valid_enwiki_edits}, "
            f"filtered={filtered_non_enwiki}, dlq={len(items)} -> {out_path}"
        )
    else:
        print(
            f"Stage counts (batch {batch_id}): received={received}, valid={valid_enwiki_edits}, "
            f"filtered={filtered_non_enwiki}, dlq=0"
        )


def update_score_windows(all_scores, latest_batch_ts=None):
    """Build 5-minute UTC event-time score summaries grouped by (window, bot, size_band, model_version, threshold)."""
    if len(all_scores) == 0:
        return

    os.makedirs(WINDOW_DIR, exist_ok=True)

    buckets = {}
    newest_dt = parse_utc_timestamp(latest_batch_ts)

    for rec in all_scores:
        dt = parse_utc_timestamp(rec.get("event_ts"))
        if dt is None:
            continue

        if newest_dt is None or dt > newest_dt:
            newest_dt = dt

        win_start_dt = dt.replace(minute=(dt.minute // 5) * 5, second=0, microsecond=0)
        win_end_dt = win_start_dt + timedelta(minutes=5)
        win_start = win_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        win_end = win_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        ver = rec.get("model_version")
        thr = rec.get("threshold")
        key = (win_start, win_end, rec.get("bot"), rec.get("size_band"), ver, thr)
        if key not in buckets:
            buckets[key] = {
                "window": {"start": win_start, "end": win_end},
                "win_end_dt": win_end_dt,
                "bot": rec.get("bot"),
                "size_band": rec.get("size_band"),
                "model_version": ver,
                "threshold": thr,
                "prose_count": 0,
                "scored_count": 0,
                "deletion_only_count": 0,
                "high_score_count": 0,
                "score_sum": 0.0,
                "delay_sum": 0.0,
                "delay_count": 0,
            }

        b = buckets[key]
        b["prose_count"] += 1
        if rec.get("deletion_only"):
            b["deletion_only_count"] += 1
        if rec.get("ai_score") is not None:
            b["scored_count"] += 1
            b["score_sum"] += float(rec["ai_score"])
            if rec.get("high_score") is True:
                b["high_score_count"] += 1
        if rec.get("end_to_end_delay") is not None:
            b["delay_sum"] += float(rec["end_to_end_delay"])
            b["delay_count"] += 1

    # Match the 15-minute revisions watermark so buckets close even on low-prose batches
    watermark_dt = None
    if newest_dt is not None:
        watermark_dt = newest_dt - timedelta(minutes=REVISIONS_WATERMARK_MINUTES)

    # A window that was already closed stays closed even if a later batch only has older edits
    latest_score_win_path = os.path.join(WINDOW_DIR, "latest_score_windows.json")
    closed_ends = set()
    if os.path.exists(latest_score_win_path):
        try:
            with open(latest_score_win_path, "r", encoding="utf-8") as f:
                for old_row in json.load(f):
                    if old_row.get("status") == "closed":
                        old_end = (old_row.get("window") or {}).get("end")
                        if old_end:
                            closed_ends.add(old_end)
        except Exception:
            pass

    summary_rows = []
    for b in buckets.values():
        if b["scored_count"] > 0:
            avg_score = round(b["score_sum"] / b["scored_count"], 3)
            high_share = round(b["high_score_count"] / b["scored_count"], 3)
        else:
            avg_score = None
            high_share = None

        if b["delay_count"] > 0:
            avg_delay = round(b["delay_sum"] / b["delay_count"], 2)
        else:
            avg_delay = None

        if b["window"]["end"] in closed_ends or (watermark_dt is not None and b["win_end_dt"] <= watermark_dt):
            status = "closed"
        else:
            status = "provisional"

        summary_rows.append({
            "window": b["window"],
            "bot": b["bot"],
            "size_band": b["size_band"],
            "model_version": b["model_version"],
            "threshold": b["threshold"],
            "prose_count": b["prose_count"],
            "scored_count": b["scored_count"],
            "deletion_only_count": b["deletion_only_count"],
            "high_score_count": b["high_score_count"],
            "high_score_share": high_share,
            "avg_ai_score": avg_score,
            "avg_delay_sec": avg_delay,
            "status": status,
        })

    summary_rows.sort(
        key=lambda r: (
            r["window"]["start"],
            r["window"]["end"],
            str(r["bot"]),
            str(r["size_band"]),
            str(r["model_version"]),
            str(r["threshold"]),
        )
    )
    write_json_atomic(latest_score_win_path, summary_rows)


def update_drift_summary(all_scores):
    """Compare the mean score and unknown-word rate of all edits stored so far with the GEN test set."""
    if len(all_scores) == 0:
        return

    os.makedirs(WINDOW_DIR, exist_ok=True)
    baseline = model_metadata.get("drift_baseline", {}) if isinstance(model_metadata, dict) else {}
    base_human_mean = baseline.get("gen_test_human_scores", {}).get("mean")
    base_ai_mean = baseline.get("gen_test_ai_scores", {}).get("mean")
    base_oov = baseline.get("gen_test_oov_rate")

    live_scores = []
    live_oovs = []
    high_count = 0
    bot_anomalies = []

    for rec in all_scores:
        if rec.get("model_version") != model_version:
            continue
        score = rec.get("ai_score")
        if score is None:
            continue
        live_scores.append(float(score))
        if rec.get("high_score") is True:
            high_count += 1
        if rec.get("oov_rate") is not None:
            live_oovs.append(float(rec["oov_rate"]))

        # Flag high-scoring routine bot edits as anomalies for README section 05 inspection
        if rec.get("bot") is True and rec.get("high_score") is True:
            bot_anomalies.append({
                "score_key": rec.get("score_key"),
                "event_ts": rec.get("event_ts"),
                "title": rec.get("title"),
                "new_revision": rec.get("new_revision"),
                "user": rec.get("user"),
                "comment": rec.get("comment"),
                "size_band": rec.get("size_band"),
                "ai_score": score,
                "threshold": rec.get("threshold"),
                "oov_rate": rec.get("oov_rate"),
                "explanation": rec.get("explanation"),
                "after_clean_preview": (rec.get("after_clean_text") or "")[:280],
            })

    bot_anomalies.sort(key=lambda item: item["ai_score"], reverse=True)

    scored_count = len(live_scores)
    if scored_count > 0:
        live_mean_score = round(sum(live_scores) / scored_count, 4)
        live_high_share = round(high_count / scored_count, 4)
    else:
        live_mean_score = None
        live_high_share = None

    if len(live_oovs) > 0:
        live_mean_oov = round(sum(live_oovs) / len(live_oovs), 4)
    else:
        live_mean_oov = None

    if live_mean_score is not None and base_human_mean is not None:
        score_shift = round(live_mean_score - float(base_human_mean), 4)
    else:
        score_shift = None

    if live_mean_oov is not None and base_oov is not None:
        oov_shift = round(live_mean_oov - float(base_oov), 4)
    else:
        oov_shift = None

    # An alert means live text looks different from the GEN test set, not that AI was found
    enough_data = scored_count >= 30
    oov_drift_alert = enough_data and oov_shift is not None and oov_shift > 0.15
    score_shift_alert = enough_data and score_shift is not None and abs(score_shift) > 0.15

    drift_report = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": model_version,
        "threshold": AI_THRESHOLD,
        "live_scored_count": scored_count,
        "live_mean_score": live_mean_score,
        "live_high_score_share": live_high_share,
        "live_mean_oov_rate": live_mean_oov,
        "baseline_human_mean_score": base_human_mean,
        "baseline_ai_mean_score": base_ai_mean,
        "baseline_oov_rate": base_oov,
        "score_shift_vs_baseline_human": score_shift,
        "oov_shift_vs_baseline": oov_shift,
        "oov_drift_alert": oov_drift_alert,
        "score_shift_alert": score_shift_alert,
        "high_scoring_bot_anomaly_count": len(bot_anomalies),
        "high_scoring_bot_anomalies": bot_anomalies[:10],
    }
    drift_path = os.path.join(WINDOW_DIR, "latest_drift.json")
    write_json_atomic(drift_path, drift_report)


def score_revisions(batch_df, batch_id):
    rows = batch_df.collect()
    if len(rows) == 0:
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics_folder = os.path.dirname(METRICS_FILE)
    if metrics_folder:
        os.makedirs(metrics_folder, exist_ok=True)

    attempted = len(rows)
    fetched = 0
    batch_scores_by_key = {}
    batch_failures_by_key = {}

    # Separate retrieval and scoring counters by bot flag (matches README sections 04 and 05)
    bot_attempted = 0
    bot_fetched = 0
    bot_usable = 0
    bot_scored = 0
    bot_high_score = 0

    human_attempted = 0
    human_fetched = 0
    human_usable = 0
    human_scored = 0
    human_high_score = 0

    unknown_bot_attempted = 0
    unknown_bot_fetched = 0
    unknown_bot_usable = 0
    unknown_bot_scored = 0
    unknown_bot_high_score = 0
    deletion_only_count = 0
    unscorable_clean_count = 0

    # Track the latest revision event_ts across ALL rows in the batch (even non-prose/failed rows)
    # so score windows can transition from provisional -> closed on low-prose batches too
    latest_batch_ts = None

    # Pass 1: clean wikitext and collect scorable records so ML inference runs in one batch
    pending_records = []
    texts_to_score = []
    scorable_indices = []

    for row in rows:
        row_dict = row.asDict()
        is_bot = row["bot"]

        row_ts_str = format_utc(row["event_ts"])
        if row_ts_str is not None and (latest_batch_ts is None or row_ts_str > latest_batch_ts):
            latest_batch_ts = row_ts_str

        if is_bot is True:
            bot_attempted += 1
        elif is_bot is False:
            human_attempted += 1
        else:
            unknown_bot_attempted += 1

        if row["status"] == "fetched":
            fetched += 1
            if is_bot is True:
                bot_fetched += 1
            elif is_bot is False:
                human_fetched += 1
            else:
                unknown_bot_fetched += 1
        else:
            fail_key = f"{row['event_id']}:{row['new_revision']}"
            batch_failures_by_key[fail_key] = {
                "fail_key": fail_key,
                "event_id": row["event_id"],
                "source": row["source"],
                "server_name": row["server_name"],
                "event_ts": format_utc(row["event_ts"]),
                "title": row["title"],
                "old_revision": row["old_revision"],
                "new_revision": row["new_revision"],
                "bot": is_bot,
                "status": row["status"],
                "error": row["error"],
            }
            continue

        # Only score diffs that Marta's worker marked as usable prose (size_band is not None)
        if row["size_band"] is None:
            continue

        # Idempotent key: wiki + revision ID + model version (guard null server_name)
        safe_server = row["server_name"] or "unknown"
        score_key = f"{safe_server}:{row['new_revision']}:{model_version}"

        after_txt = row["after"] or ""
        before_txt = row["before"] or ""

        # Clean raw MediaWiki wikitext into plain prose before scoring (matches offline training)
        before_clean = clean_wikitext(before_txt, min_words_per_line=1)
        after_clean = clean_wikitext(after_txt, min_words_per_line=1)
        clean_word_count = count_prose_words(after_clean)

        # Never score empty, markup-only, deletion-only, too-short, or unchanged cleaned text
        if not after_txt.strip():
            deletion_only = True
            skip_reason = "deletion_only"
        elif clean_word_count == 0:
            deletion_only = False
            skip_reason = "no_clean_prose"
        elif row["added_words"] == 0:
            # Words were only removed, so the remaining text was written by earlier editors
            deletion_only = True
            skip_reason = "deletion_only"
        elif clean_word_count < MIN_SCORABLE_WORDS:
            deletion_only = False
            skip_reason = "too_short_after_cleaning"
        elif before_clean == after_clean:
            deletion_only = False
            skip_reason = "unchanged_prose"
        else:
            deletion_only = False
            skip_reason = None

        # Only compute real wall-clock delay for live events (clamped >= 0.0 for tiny clock skew)
        if row["event_ts"] is not None:
            event_time_str = format_utc(row["event_ts"])
            if row["source"] == "live":
                delay_sec = max(0.0, round(time.time() - row["event_ts"].timestamp(), 2))
            else:
                delay_sec = None
        else:
            event_time_str = None
            delay_sec = None

        record = {
            "score_key": score_key,
            "event_id": row["event_id"],
            "source": row["source"],
            "server_name": safe_server,
            "event_ts": event_time_str,
            "title": row["title"],
            "old_revision": row["old_revision"],
            "new_revision": row["new_revision"],
            "bot": is_bot,
            "user": row_dict.get("user"),
            "comment": row_dict.get("comment"),
            "removed_words": row["removed_words"],
            "added_words": row["added_words"],
            "size_band": row["size_band"],
            "before_text": before_txt,
            "after_text": after_txt,
            "before_clean_text": before_clean,
            "after_clean_text": after_clean,
            "clean_word_count": clean_word_count,
            "deletion_only": deletion_only,
            "skip_reason": skip_reason,
            "ai_score": None,
            "ai_score_before": None,
            "score_change": None,
            "high_score": None,
            "threshold": AI_THRESHOLD,
            "oov_rate": None,
            "explanation": None,
            "end_to_end_delay": delay_sec,
            "model_version": model_version,
        }

        if skip_reason is None:
            scorable_indices.append(len(pending_records))
            texts_to_score.append(after_clean)
        pending_records.append(record)

    # Pass 2: Run batched ML inference once for all scorable rows in this micro-batch
    if len(texts_to_score) > 0:
        batch_probs = predict_ai_scores(texts_to_score)
        for rec_idx, clean_text, prob in zip(scorable_indices, texts_to_score, batch_probs):
            edit = pending_records[rec_idx]
            exact_prob = float(prob)
            edit["ai_score"] = round(exact_prob, 3)
            edit["high_score"] = exact_prob >= AI_THRESHOLD
            edit["oov_rate"] = compute_clean_oov(clean_text)
            edit["explanation"] = explain_clean_text(clean_text, top_k=5)

            # Track A scores the whole paragraph; score the old version too so we can see what changed
            if count_prose_words(edit["before_clean_text"]) >= MIN_SCORABLE_WORDS:
                before_prob = float(predict_ai_score(edit["before_clean_text"]))
                edit["ai_score_before"] = round(before_prob, 3)
                edit["score_change"] = round(edit["ai_score"] - edit["ai_score_before"], 3)

    # Pass 3: Deduplicate within batch by score_key and tally per-bot scoring metrics
    for record in pending_records:
        score_key = record["score_key"]
        is_bot = record["bot"]
        score = record["ai_score"]
        is_high = record["high_score"]
        if score_key not in batch_scores_by_key:
            if record["deletion_only"]:
                deletion_only_count += 1
            elif record["skip_reason"] is not None:
                unscorable_clean_count += 1

            if is_bot is True:
                bot_usable += 1
                if score is not None:
                    bot_scored += 1
                    if is_high:
                        bot_high_score += 1
            elif is_bot is False:
                human_usable += 1
                if score is not None:
                    human_scored += 1
                    if is_high:
                        human_high_score += 1
            else:
                unknown_bot_usable += 1
                if score is not None:
                    unknown_bot_scored += 1
                    if is_high:
                        unknown_bot_high_score += 1
        batch_scores_by_key[score_key] = record

    results = list(batch_scores_by_key.values())
    usable = len(results)

    if attempted > 0:
        diff_success = round(fetched / attempted, 3)
    else:
        diff_success = 0.0

    if fetched > 0:
        prose_yield = round(usable / fetched, 3)
    else:
        prose_yield = 0.0

    if bot_attempted > 0:
        bot_diff_success = round(bot_fetched / bot_attempted, 3)
    else:
        bot_diff_success = None

    if human_attempted > 0:
        human_diff_success = round(human_fetched / human_attempted, 3)
    else:
        human_diff_success = None

    if bot_scored > 0:
        bot_high_score_share = round(bot_high_score / bot_scored, 3)
    else:
        bot_high_score_share = None

    if human_scored > 0:
        human_high_score_share = round(human_high_score / human_scored, 3)
    else:
        human_high_score_share = None

    # Upsert batch health stats by batch_id so a crash/retry never duplicates metrics
    batch_summary = {
        "batch_id": batch_id,
        "model_version": model_version,
        "threshold": AI_THRESHOLD,
        "attempted": attempted,
        "fetched": fetched,
        "usable_prose": usable,
        "deletion_only": deletion_only_count,
        "unscorable_after_cleaning": unscorable_clean_count,
        "diff_success": diff_success,
        "prose_yield": prose_yield,
        "bot_attempted": bot_attempted,
        "bot_fetched": bot_fetched,
        "bot_usable": bot_usable,
        "bot_scored": bot_scored,
        "bot_high_score": bot_high_score,
        "bot_diff_success": bot_diff_success,
        "bot_high_score_share": bot_high_score_share,
        "human_attempted": human_attempted,
        "human_fetched": human_fetched,
        "human_usable": human_usable,
        "human_scored": human_scored,
        "human_high_score": human_high_score,
        "human_diff_success": human_diff_success,
        "human_high_score_share": human_high_score_share,
        "unknown_bot_attempted": unknown_bot_attempted,
        "unknown_bot_fetched": unknown_bot_fetched,
        "unknown_bot_usable": unknown_bot_usable,
        "unknown_bot_scored": unknown_bot_scored,
        "unknown_bot_high_score": unknown_bot_high_score,
    }

    metrics_by_id = {}
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE, "r", encoding="utf-8") as mf:
            for line in mf:
                line = line.strip()
                if not line:
                    continue
                old_item = json.loads(line)
                metrics_by_id[old_item["batch_id"]] = old_item

    metrics_by_id[batch_id] = batch_summary
    all_metrics = []
    for key in sorted(metrics_by_id.keys()):
        all_metrics.append(metrics_by_id[key])
    write_jsonl_atomic(METRICS_FILE, all_metrics)

    # Save failed diff retrievals separately so the dashboard can inspect retrieval failures
    if len(batch_failures_by_key) > 0:
        fail_file = os.path.join(OUTPUT_DIR, "failed_revisions.jsonl")
        fails_by_key = {}
        if os.path.exists(fail_file):
            with open(fail_file, "r", encoding="utf-8") as ff:
                for line in ff:
                    line = line.strip()
                    if not line:
                        continue
                    old_fail = json.loads(line)
                    fails_by_key[old_fail["fail_key"]] = old_fail

        for key, item in batch_failures_by_key.items():
            fails_by_key[key] = item

        all_fails = list(fails_by_key.values())
        all_fails.sort(key=lambda r: (r["event_ts"] or "", r["fail_key"]))
        write_jsonl_atomic(fail_file, all_fails)

    # Save scored edits:
    # 1. Per-batch snapshot (batch_<id>.jsonl)
    # 2. Deduplicated master file (scores.jsonl) upserted by score_key so replay/restart never inflates counts
    # 3. 5-minute event-time score windows (window_metrics/latest_score_windows.json) by bot, size_band, and model_version
    new_scores = 0
    duplicate_scores = 0
    scores_file = os.path.join(OUTPUT_DIR, "scores.jsonl")
    scores_by_key = {}
    if os.path.exists(scores_file):
        with open(scores_file, "r", encoding="utf-8") as sf:
            for line in sf:
                line = line.strip()
                if not line:
                    continue
                old_score = json.loads(line)
                scores_by_key[old_score["score_key"]] = old_score

    if len(results) > 0:
        out_file = os.path.join(OUTPUT_DIR, f"batch_{batch_id}.jsonl")
        write_jsonl_atomic(out_file, results)

        for item in results:
            if item["score_key"] in scores_by_key:
                duplicate_scores += 1
            else:
                new_scores += 1
            scores_by_key[item["score_key"]] = item

        all_scores = list(scores_by_key.values())
        all_scores.sort(key=lambda r: (r["event_ts"] or "", r["score_key"]))
        write_jsonl_atomic(scores_file, all_scores)
        update_score_windows(all_scores, latest_batch_ts=latest_batch_ts)
        update_drift_summary(all_scores)
    elif len(scores_by_key) > 0 and latest_batch_ts is not None:
        # Even when a batch has 0 usable prose diffs, advance window closure using the batch timestamp
        all_scores = list(scores_by_key.values())
        update_score_windows(all_scores, latest_batch_ts=latest_batch_ts)

    total_stored = len(scores_by_key)

    print(
        f"Revisions batch {batch_id}: tried={attempted}, fetched={fetched}, usable={usable} "
        f"| diff_success={diff_success}, prose_yield={prose_yield} "
        f"| bot={bot_fetched}/{bot_attempted}, human={human_fetched}/{human_attempted} "
        f"| stored={total_stored} (new={new_scores}, updated_dup={duplicate_scores})"
    )


def save_windows(batch_df, batch_id):
    rows = batch_df.collect()
    if len(rows) == 0:
        return

    os.makedirs(WINDOW_DIR, exist_ok=True)

    # Convert Spark rows into plain dicts so null fields (like bot=None or avg_byte_delta=None) are kept
    batch_records = []
    for row in rows:
        row_dict = row.asDict()
        avg_delta = row["avg_byte_delta"]
        if avg_delta is not None:
            avg_delta = round(float(avg_delta), 2)

        record = {
            "window": {
                "start": format_utc(row["window"]["start"]),
                "end": format_utc(row["window"]["end"]),
            },
            "bot": row["bot"],
            "edit_count": int(row["edit_count"]),
            "translation_edits": int(row["translation_edits"]),
            "avg_byte_delta": avg_delta,
            "last_event_ts": format_utc(row_dict.get("last_event_ts")),
            "status": "provisional",
        }
        batch_records.append(record)

    # Load previous windows so update-mode batches merge cleanly instead of wiping earlier windows
    latest_path = os.path.join(WINDOW_DIR, "latest_windows.json")
    merged = {}
    if os.path.exists(latest_path):
        with open(latest_path, "r", encoding="utf-8") as f:
            old_records = json.load(f)
        for rec in old_records:
            key = (rec["window"]["start"], rec["window"]["end"], rec["bot"])
            merged[key] = rec

    for rec in batch_records:
        key = (rec["window"]["start"], rec["window"]["end"], rec["bot"])
        merged[key] = rec

    # Mark windows as "closed" once their end time is at or before (max_event_ts - 2 minutes)
    newest_dt = None
    for rec in merged.values():
        ts_dt = parse_utc_timestamp(rec.get("last_event_ts"))
        if ts_dt is not None and (newest_dt is None or ts_dt > newest_dt):
            newest_dt = ts_dt

    watermark_dt = None
    if newest_dt is not None:
        watermark_dt = newest_dt - timedelta(minutes=WATERMARK_MINUTES)

    all_records = list(merged.values())
    for rec in all_records:
        end_dt = parse_utc_timestamp(rec["window"].get("end"))
        if watermark_dt is not None and end_dt is not None and end_dt <= watermark_dt:
            rec["status"] = "closed"
        else:
            rec["status"] = "provisional"

    all_records.sort(key=lambda r: (r["window"]["start"], r["window"]["end"], str(r["bot"])))

    batch_path = os.path.join(WINDOW_DIR, f"window_batch_{batch_id}.json")
    write_json_atomic(batch_path, batch_records)
    write_json_atomic(latest_path, all_records)

    print(f"\n--- 5-minute window summary (batch {batch_id}: {len(batch_records)} updated, {len(all_records)} total) ---")
    for rec in batch_records:
        print(
            f"  [{rec['window']['start']} .. {rec['window']['end']}] "
            f"bot={rec['bot']} edits={rec['edit_count']} "
            f"translations={rec['translation_edits']} avg_delta={rec['avg_byte_delta']} ({rec['status']})"
        )


def save_sessions(batch_df, batch_id):
    rows = batch_df.collect()
    if len(rows) == 0:
        return

    # Only keep pages edited at least twice inside the same 2-minute session
    batch_records = []
    for row in rows:
        if row["edit_count"] < 2:
            continue

        record = {
            "session_window": {
                "start": format_utc(row["session_window"]["start"]),
                "end": format_utc(row["session_window"]["end"]),
            },
            "title": row["title"],
            "edit_count": int(row["edit_count"]),
            "bot_edits": int(row["bot_edits"]),
            "human_edits": int(row["human_edits"]),
            "unknown_bot_edits": int(row["unknown_bot_edits"]),
            "status": "closed",
        }
        batch_records.append(record)

    if len(batch_records) == 0:
        return

    os.makedirs(WINDOW_DIR, exist_ok=True)

    # Merge closed bursts so append-mode batches keep earlier bursts instead of erasing them
    latest_path = os.path.join(WINDOW_DIR, "latest_sessions.json")
    merged = {}
    if os.path.exists(latest_path):
        with open(latest_path, "r", encoding="utf-8") as f:
            old_records = json.load(f)
        for rec in old_records:
            key = (rec["session_window"]["start"], rec["session_window"]["end"], rec["title"])
            merged[key] = rec

    for rec in batch_records:
        key = (rec["session_window"]["start"], rec["session_window"]["end"], rec["title"])
        merged[key] = rec

    all_records = list(merged.values())
    all_records.sort(key=lambda r: (r["session_window"]["start"], r["session_window"]["end"], r["title"]))

    batch_path = os.path.join(WINDOW_DIR, f"session_batch_{batch_id}.json")
    write_json_atomic(batch_path, batch_records)
    write_json_atomic(latest_path, all_records)

    print(f"\n--- Repeat-edit sessions (batch {batch_id}: {len(batch_records)} closed, {len(all_records)} total) ---")
    for rec in batch_records:
        print(
            f"  [{rec['session_window']['start']} .. {rec['session_window']['end']}] "
            f"title={rec['title']!r} edits={rec['edit_count']} "
            f"(bot={rec['bot_edits']}, human={rec['human_edits']}, unknown={rec['unknown_bot_edits']})"
        )


def save_sliding(batch_df, batch_id):
    rows = batch_df.collect()
    if len(rows) == 0:
        return

    os.makedirs(WINDOW_DIR, exist_ok=True)

    batch_records = []
    for row in rows:
        row_dict = row.asDict()
        avg_delta = row["avg_byte_delta"]
        if avg_delta is not None:
            avg_delta = round(float(avg_delta), 2)

        record = {
            "window": {
                "start": format_utc(row["window"]["start"]),
                "end": format_utc(row["window"]["end"]),
            },
            "bot": row["bot"],
            "edit_count": int(row["edit_count"]),
            "translation_edits": int(row["translation_edits"]),
            "avg_byte_delta": avg_delta,
            "last_event_ts": format_utc(row_dict.get("last_event_ts")),
            "status": "provisional",
        }
        batch_records.append(record)

    # Merge into latest_sliding.json so update-mode batches never erase earlier sliding windows
    latest_path = os.path.join(WINDOW_DIR, "latest_sliding.json")
    merged = {}
    if os.path.exists(latest_path):
        with open(latest_path, "r", encoding="utf-8") as f:
            old_records = json.load(f)
        for rec in old_records:
            key = (rec["window"]["start"], rec["window"]["end"], rec["bot"])
            merged[key] = rec

    for rec in batch_records:
        key = (rec["window"]["start"], rec["window"]["end"], rec["bot"])
        merged[key] = rec

    newest_dt = None
    for rec in merged.values():
        ts_dt = parse_utc_timestamp(rec.get("last_event_ts"))
        if ts_dt is not None and (newest_dt is None or ts_dt > newest_dt):
            newest_dt = ts_dt

    watermark_dt = None
    if newest_dt is not None:
        watermark_dt = newest_dt - timedelta(minutes=WATERMARK_MINUTES)

    all_records = list(merged.values())
    for rec in all_records:
        end_dt = parse_utc_timestamp(rec["window"].get("end"))
        if watermark_dt is not None and end_dt is not None and end_dt <= watermark_dt:
            rec["status"] = "closed"
        else:
            rec["status"] = "provisional"

    all_records.sort(key=lambda r: (r["window"]["start"], r["window"]["end"], str(r["bot"])))

    batch_path = os.path.join(WINDOW_DIR, f"sliding_batch_{batch_id}.json")
    write_json_atomic(batch_path, batch_records)
    write_json_atomic(latest_path, all_records)

    print(f"Sliding windows (batch {batch_id}): {len(batch_records)} updated, {len(all_records)} total -> {latest_path}")


def keep_valid_events(checked_df):
    """Keep valid English article edits and drop duplicate event_ids within the 2-min watermark."""
    return (
        checked_df
        .filter(col("error").isNull())
        .withWatermark("event_ts", f"{WATERMARK_MINUTES} minutes")
        .dropDuplicatesWithinWatermark(["event_id"])
    )


def keep_valid_revisions(rev_checked_df):
    """Keep valid revision diffs and drop duplicates within the 15-min revision watermark."""
    return (
        rev_checked_df
        .filter(col("rev_error").isNull())
        .drop("raw_rev_value", "rev_error")
        .withWatermark("event_ts", REVISIONS_WATERMARK)
        .dropDuplicatesWithinWatermark(["event_id", "new_revision"])
    )


def count_edits(valid_df, time_window):
    """Count edits, translations, and average byte delta per time window and bot flag."""
    return (
        valid_df
        .groupBy(time_window, col("bot"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("is_translation") == True, 1)).alias("translation_edits"),
            avg("byte_delta").alias("avg_byte_delta"),
            spark_max("event_ts").alias("last_event_ts"),
        )
    )


def tumbling_windows(valid_df):
    """Build 5-minute tumbling windows by bot flag."""
    return count_edits(valid_df, window(col("event_ts"), "5 minutes"))


def sliding_windows(valid_df):
    """Build 10-minute sliding windows (advancing every 2 minutes) by bot flag."""
    return count_edits(valid_df, window(col("event_ts"), "10 minutes", "2 minutes"))


def edit_sessions(valid_df):
    """Group edits on the same normalized article title into 2-minute inactivity sessions."""
    return (
        valid_df
        .groupBy(session_window(col("event_ts"), "2 minutes"), col("title"))
        .agg(
            count("*").alias("edit_count"),
            count(when(col("bot") == True, 1)).alias("bot_edits"),
            count(when(col("bot") == False, 1)).alias("human_edits"),
            count(when(col("bot").isNull(), 1)).alias("unknown_bot_edits"),
        )
    )


class ProgressLog(StreamingQueryListener):
    """Record per-batch Spark metrics (dropped late rows, dropped duplicates, batch duration)."""

    def onQueryProgress(self, event):
        progress = event.progress
        late_rows = 0
        duplicates = 0
        for operator in progress.stateOperators or []:
            late_rows += int(getattr(operator, "numRowsDroppedByWatermark", 0) or 0)
            custom = getattr(operator, "customMetrics", None) or {}
            duplicates += int(custom.get("numDroppedDuplicateRows", 0) or 0)

        durations = progress.durationMs or {}
        event_time = progress.eventTime or {}
        line = {
            "query": progress.name,
            "batch_id": progress.batchId,
            "batch_started": progress.timestamp,
            "batch_ms": durations.get("triggerExecution"),
            "input_rows": progress.numInputRows,
            "late_rows_dropped": late_rows,
            "duplicates_dropped": duplicates,
            "watermark": event_time.get("watermark"),
        }
        with _PROGRESS_LOCK:
            os.makedirs(os.path.dirname(PROGRESS_FILE) or ".", exist_ok=True)
            with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")

    # Required StreamingQueryListener hooks (no action needed)
    def onQueryStarted(self, event):
        pass

    def onQueryIdle(self, event):
        pass

    def onQueryTerminated(self, event):
        pass


def check_before_start():
    """Stop with a clear error before Spark writes placeholder scores or overwrites old counts."""
    first_server = KAFKA_SERVER.split(",")[0].strip()
    try:
        host, port_str = first_server.rsplit(":", 1)
        conn = socket.create_connection((host, int(port_str)), timeout=5)
        conn.close()
    except (OSError, ValueError) as err:
        sys.exit(
            f"Kafka is not reachable at {KAFKA_SERVER} ({err}). "
            "Start it first with: docker compose up -d --wait kafka"
        )

    if model is None:
        sys.exit(
            f"No Track A model found at {PORTABLE_MODEL_PATH}. "
            "Refusing to start so placeholder scores are not written."
        )

    # A fresh checkpoint starts again at batch 0 and would overwrite earlier batch counts in OUTPUT_BASE
    output_has_data = (
        os.path.exists(STAGE_COUNTS_FILE)
        or os.path.exists(METRICS_FILE)
        or os.path.exists(os.path.join(OUTPUT_DIR, "scores.jsonl"))
    )
    checkpoint_has_state = os.path.isdir(CHECKPOINT_DIR) and len(os.listdir(CHECKPOINT_DIR)) > 0
    if output_has_data and not checkpoint_has_state:
        sys.exit(
            f"{OUTPUT_BASE} already contains results but {CHECKPOINT_DIR} is new or empty. "
            "Use a fresh OUTPUT_BASE or delete the old output folder first."
        )


def main():
    check_before_start()
    spark = (
        SparkSession.builder
        .appName("WikiEditStreaming")
        .config("spark.jars.packages", KAFKA_PACKAGE)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        # Disable Spark 4 ANSI mode so bad date strings cast to NULL (routed to DLQ) instead of crashing the stream
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    spark.streams.addListener(ProgressLog())

    # ------------------------------------------------------------
    # Part A: Read raw Wikimedia events from Marta's raw topic
    # ------------------------------------------------------------
    raw_kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVER)
        .option("subscribe", RAW_TOPIC)
        .option("startingOffsets", STARTING_OFFSETS)
        .option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
        .option("failOnDataLoss", "false")
        .load()
    )
    raw_df = raw_kafka_df.select(col("value").cast("string").alias("raw_value"))
    parsed_df = parse_raw_events(raw_df)
    checked_df = validate_raw_events(parsed_df)

    # Bounded deduplication: drop duplicate event_ids inside the 2-minute watermark
    valid_df = keep_valid_events(checked_df)

    # Start all streaming queries inside try/finally so a partial failure never leaks queries
    queries = []
    stopping = False

    def handle_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    try:
        # Query 1: Track stage counts and save only genuinely malformed/broken events to invalid_events/
        invalid_query = (
            checked_df.writeStream
            .trigger(processingTime="10 seconds")
            .foreachBatch(save_invalid)
            .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "invalid"))
            .queryName("invalid")
            .start()
        )
        queries.append(invalid_query)

        # Each stateful window query (tumbling, session, sliding) keeps its own checkpoint
        # and state store, as required by Spark Structured Streaming.
        # Query 2: 5-minute tumbling windows by bot flag
        windows_df = tumbling_windows(valid_df)

        window_query = (
            windows_df.writeStream
            .outputMode("update")
            .trigger(processingTime="10 seconds")
            .foreachBatch(save_windows)
            .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "windows"))
            .queryName("windows")
            .start()
        )
        queries.append(window_query)

        # Query 3: 2-minute session windows per normalized article title (append mode)
        sessions_df = edit_sessions(valid_df)

        session_query = (
            sessions_df.writeStream
            .outputMode("append")
            .trigger(processingTime="10 seconds")
            .foreachBatch(save_sessions)
            .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "sessions"))
            .queryName("sessions")
            .start()
        )
        queries.append(session_query)

        # Query 4: 10-minute sliding windows (updated every 2 minutes) by bot flag
        sliding_df = sliding_windows(valid_df)

        sliding_query = (
            sliding_df.writeStream
            .outputMode("update")
            .trigger(processingTime="10 seconds")
            .foreachBatch(save_sliding)
            .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "sliding"))
            .queryName("sliding")
            .start()
        )
        queries.append(sliding_query)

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
            .option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
            .option("failOnDataLoss", "false")
            .load()
        )

        rev_checked_df = parse_revisions_checked(rev_kafka_df)

        # Query 5a: Route malformed revision messages to invalid_events/ instead of dropping silently
        rev_invalid_query = (
            rev_checked_df
            .filter(col("rev_error").isNotNull())
            .writeStream
            .trigger(processingTime="10 seconds")
            .foreachBatch(save_invalid_revisions)
            .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "rev_invalid"))
            .queryName("rev_invalid")
            .start()
        )
        queries.append(rev_invalid_query)

        revisions_df = keep_valid_revisions(rev_checked_df)

        # Query 5b: Score usable prose diffs and record retrieval health metrics
        score_query = (
            revisions_df.writeStream
            .trigger(processingTime="10 seconds")
            .foreachBatch(score_revisions)
            .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "scored"))
            .queryName("scored")
            .start()
        )
        queries.append(score_query)

        print(f"Spark streaming started on {KAFKA_SERVER}")
        print(f"  raw topic       : {RAW_TOPIC} (startingOffsets={STARTING_OFFSETS})")
        print(f"  revisions topic : {REVISIONS_TOPIC} (startingOffsets={STARTING_OFFSETS})")
        print(f"  checkpoints     : {CHECKPOINT_DIR}")
        print(f"  output folder   : {OUTPUT_BASE}")
        if isinstance(model, PortableTextDetector):
            print(f"  model           : {model_version} portable loaded from {PORTABLE_MODEL_PATH} (threshold={AI_THRESHOLD})")
        elif model is not None:
            print(f"  model           : {model_version} joblib loaded from {MODEL_PATH} (threshold={AI_THRESHOLD})")
        else:
            print(f"  model           : {model_version} placeholder (no model found, threshold={AI_THRESHOLD})")

        while not stopping:
            for q in queries:
                if q.exception() is not None:
                    raise q.exception()
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping Spark...")
        for q in queries:
            try:
                if q.isActive:
                    q.stop()
            except Exception:
                pass
        try:
            spark.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
