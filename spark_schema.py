from pyspark.sql.types import (
    BooleanType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# Explicit schema for Wikimedia recentchange SSE JSON events
EVENT_SCHEMA = StructType([
    StructField("meta", StructType([
        StructField("dt", StringType(), True),
        StructField("id", StringType(), True),
    ]), True),
    StructField("server_name", StringType(), True),
    StructField("type", StringType(), True),
    StructField("namespace", IntegerType(), True),
    StructField("bot", BooleanType(), True),
    StructField("title", StringType(), True),
    StructField("page_id", LongType(), True),
    StructField("user", StringType(), True),
    StructField("revision", StructType([
        StructField("old", LongType(), True),
        StructField("new", LongType(), True),
    ]), True),
    StructField("length", StructType([
        StructField("old", IntegerType(), True),
        StructField("new", IntegerType(), True),
    ]), True),
])
