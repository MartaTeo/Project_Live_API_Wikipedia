from pyspark.sql.types import StructType, StructField, StringType, IntegerType, LongType, BooleanType

# Schema for Marta's raw Wikimedia topic: wiki.recentchange.raw.v1 (and wiki.replay.raw.v1)
EVENT_SCHEMA = StructType([
    StructField("meta", StructType([
        StructField("id", StringType(), True),
        StructField("dt", StringType(), True),
    ]), True),
    StructField("id", LongType(), True),
    StructField("timestamp", LongType(), True),
    StructField("server_name", StringType(), True),
    StructField("wiki", StringType(), True),
    StructField("type", StringType(), True),
    StructField("namespace", IntegerType(), True),
    StructField("bot", BooleanType(), True),
    StructField("title", StringType(), True),
    StructField("user", StringType(), True),
    StructField("comment", StringType(), True),
    StructField("revision", StructType([
        StructField("old", LongType(), True),
        StructField("new", LongType(), True),
    ]), True),
    StructField("length", StructType([
        StructField("old", LongType(), True),
        StructField("new", LongType(), True),
    ]), True),
    StructField("log_id", LongType(), True),
    StructField("log_type", StringType(), True),
    StructField("log_action", StringType(), True),
])

# Schema for Marta's revision diff topic: wiki.recentchange.revisions.v1 (and wiki.replay.revisions.v1)
REVISION_SCHEMA = StructType([
    StructField("schema_version", IntegerType(), True),
    StructField("source", StringType(), True),
    StructField("event_id", StringType(), True),
    StructField("server_name", StringType(), True),
    StructField("title", StringType(), True),
    StructField("namespace", IntegerType(), True),
    StructField("timestamp", LongType(), True),
    StructField("bot", BooleanType(), True),
    StructField("user", StringType(), True),
    StructField("comment", StringType(), True),
    StructField("old_revision", LongType(), True),
    StructField("new_revision", LongType(), True),
    StructField("status", StringType(), True),
    StructField("error", StringType(), True),
    StructField("removed_words", IntegerType(), True),
    StructField("added_words", IntegerType(), True),
    StructField("size_band", StringType(), True),
    StructField("before", StringType(), True),
    StructField("after", StringType(), True),
    StructField("processed_at", StringType(), True),
    StructField("upstream_topic", StringType(), True),
    StructField("upstream_partition", IntegerType(), True),
    StructField("upstream_offset", LongType(), True),
])
