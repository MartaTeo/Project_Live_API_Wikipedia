import argparse
import hashlib
import json
import logging
import math
import os
import re
import signal
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_diff import BANDS, STREAM, enrich, retry_after_seconds

RAW = "wiki.recentchange.raw.v1"
REVISIONS = "wiki.recentchange.revisions.v1"
REPLAY_RAW = "wiki.replay.raw.v1"
REPLAY_REVISIONS = "wiki.replay.revisions.v1"
CONTACT = "https://github.com/MartaTeo/Project_Live_API_Wikipedia"
WIKI_HOST = re.compile(r"(?!www\.|test\.|test2\.|nostalgia\.|nost\.|sep11\.|ten\.)[a-z0-9-]+\.wikipedia\.org\Z")
LOGGER = logging.getLogger("wikipedia-kafka")
MAX_UNIX_TIMESTAMP = 4102444800
MAX_REVISION_ID = 2**63 - 1


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_json(value):
    decoded = json.loads(value)
    json_bytes(decoded)
    return decoded


def decode_event(value):
    event = decode_json(value)
    if not isinstance(event, dict):
        raise ValueError("Expected a JSON object")
    return event


def event_identity(event):
    meta = event.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("id"), str) and meta["id"]:
        return meta["id"]
    event_id = event.get("id")
    if type(event_id) is int:
        return f"{event['server_name']}:{event_id}"
    return hashlib.sha256(json_bytes(event)).hexdigest()


def event_key(event):
    host = event["server_name"]
    title = event.get("title")
    title = " ".join(title.replace("_", " ").split()) if isinstance(title, str) else ""
    if not title:
        return f"{host}|event|{event_identity(event)}".encode("utf-8")
    namespace = event.get("namespace")
    namespace = namespace if type(namespace) is int else "unknown"
    return f"{host}|{namespace}|{title}".encode("utf-8")


def wikipedia_event(event):
    return (
        isinstance(event, dict)
        and isinstance(event.get("server_name"), str)
        and WIKI_HOST.fullmatch(event["server_name"]) is not None
        and (not isinstance(event.get("meta"), dict) or event["meta"].get("domain") != "canary")
    )


def event_time_ms(event):
    timestamp = event.get("timestamp")
    return timestamp * 1000 if type(timestamp) is int and 0 < timestamp < MAX_UNIX_TIMESTAMP else None


class DeliveryTimeout(RuntimeError):
    pass


class Publisher:
    def __init__(self, bootstrap):
        self.client = Producer({
            "bootstrap.servers": bootstrap,
            "enable.idempotence": True,
            "acks": "all",
            "linger.ms": 0,
            "message.timeout.ms": 15000,
        })

    def publish(self, topic, key, payload, timestamp=None):
        receipts = []

        def delivered(error, message):
            receipts.append((error, message))

        options = {"timestamp": timestamp} if timestamp is not None else {}
        self.client.produce(topic, key=key, value=json_bytes(payload), on_delivery=delivered, **options)
        if self.client.flush(16) or not receipts:
            raise DeliveryTimeout(f"Kafka did not acknowledge a message on {topic}")
        error, message = receipts[0]
        if error is not None:
            raise KafkaException(error)
        return message.partition(), message.offset()


def event_stream(response):
    event_type, identifier, data = "message", None, []
    for index, raw in enumerate(response):
        line = raw.decode("utf-8").rstrip("\r\n")
        if index == 0:
            line = line.removeprefix("\ufeff")
        if not line:
            if data:
                yield event_type or "message", identifier, "\n".join(data)
            elif identifier is not None:
                yield "cursor", identifier, ""
            event_type, identifier, data = "message", None, []
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event_type = value
        elif field == "id" and "\x00" not in value:
            identifier = value
        elif field == "data":
            data.append(value)


def save_cursor(path, identifier):
    staging = path.with_suffix(".tmp")
    staging.write_text(identifier, encoding="utf-8")
    staging.replace(path)


def ingest(args):
    publisher = Publisher(args.bootstrap)
    args.cursor.parent.mkdir(parents=True, exist_ok=True)
    cursor = args.cursor.read_text(encoding="utf-8") if args.cursor.exists() else ""
    produced = 0
    received = filtered = malformed = 0
    retry = 1
    while args.limit is None or produced < args.limit:
        headers = {"User-Agent": f"TheEditBetweenKafka/1.0 ({args.contact})", "Accept": "text/event-stream"}
        if cursor:
            headers["Last-Event-ID"] = cursor
        delay = retry
        try:
            with urlopen(Request(STREAM, headers=headers), timeout=25) as response:
                LOGGER.info("Connected to Wikimedia; acknowledged this run: %s", produced)
                for kind, identifier, data in event_stream(response):
                    if kind == "error":
                        raise OSError("Wikimedia returned an SSE error")
                    if kind == "message":
                        received += 1
                        try:
                            event = decode_event(data)
                        except (ValueError, RecursionError):
                            LOGGER.warning("Discarded a malformed Wikimedia payload")
                            malformed += 1
                            event = None
                        if wikipedia_event(event):
                            publisher.publish(RAW, event_key(event), event, event_time_ms(event))
                            produced += 1
                            if produced == 1 or produced % 100 == 0:
                                LOGGER.info("Acknowledged %s events on %s", produced, RAW)
                        elif event is not None:
                            filtered += 1
                        if received % 100 == 0:
                            LOGGER.info("Producer totals: received=%s acknowledged=%s filtered=%s malformed=%s",
                                        received, produced, filtered, malformed)
                    if identifier is not None and identifier != cursor:
                        save_cursor(args.cursor, identifier)
                        cursor = identifier
                    delay = 1
                    if args.limit is not None and produced >= args.limit:
                        return
                LOGGER.warning("Wikimedia closed the connection")
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
            delay = max(delay, retry_after_seconds(retry_after))
            LOGGER.warning("Wikimedia returned HTTP %s; reconnecting in %s seconds", exc.code, delay)
        except (URLError, HTTPException, OSError, UnicodeDecodeError) as exc:
            if getattr(exc, "filename", None) is not None:
                raise
            LOGGER.warning("Wikimedia connection interrupted: %s", exc)
        time.sleep(delay)
        retry = min(delay * 2, 60)


def revision_pair(event):
    if (
        not wikipedia_event(event)
        or event.get("server_name") != "en.wikipedia.org"
        or type(event.get("namespace")) is not int
        or event["namespace"] != 0
        or event.get("type") != "edit"
        or type(event.get("bot")) is not bool
    ):
        return None
    ids = event.get("revision")
    if not isinstance(ids, dict):
        return None
    old, new = ids.get("old"), ids.get("new")
    if any(type(value) is not int or not 0 < value <= MAX_REVISION_ID for value in (old, new)) or old == new:
        return None
    return {"old_revision": old, "new_revision": new}


def enriched_record(event, pair, result, topic, partition, offset, source):
    return {
        "schema_version": 1,
        "source": source,
        "event_id": event_identity(event),
        "server_name": event["server_name"],
        "namespace": event.get("namespace"),
        "title": event.get("title") if isinstance(event.get("title"), str) else None,
        "timestamp": event.get("timestamp") if event_time_ms(event) is not None else None,
        "bot": event.get("bot"),
        "user": event.get("user") if isinstance(event.get("user"), str) else None,
        "comment": event.get("comment") if isinstance(event.get("comment"), str) else None,
        **pair,
        "status": result["status"],
        "error": result.get("error"),
        "removed_words": result.get("removed_words"),
        "added_words": result.get("added_words"),
        "size_band": result.get("size_band"),
        "before": result.get("before"),
        "after": result.get("after"),
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "upstream_topic": topic,
        "upstream_partition": partition,
        "upstream_offset": offset,
    }


def consumer_for(args, group, offset):
    return Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": group,
        "auto.offset.reset": offset,
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
    })


def next_message(consumer):
    message = consumer.poll(1.0)
    if message is not None and message.error():
        error = message.error()
        if error.code() == KafkaError._PARTITION_EOF:
            return None
        if error.retriable() and not error.fatal():
            LOGGER.warning("Kafka consumer will retry: %s", error)
            return None
        raise KafkaException(error)
    return message


def log_sampling_counts(received, malformed, groups):
    LOGGER.info("Revision worker totals: received=%s malformed=%s", received, malformed)
    for bot, counts in groups.items():
        LOGGER.info("%s: eligible=%s cooldown_skipped=%s attempted=%s fetched=%s failed=%s prose=%s",
                    "Bot-marked" if bot else "Unflagged", counts["eligible"], counts["cooldown_skipped"],
                    counts["attempted"], counts["fetched"], counts["failed"], counts["prose"])


def revision_worker(args):
    publisher = Publisher(args.bootstrap)
    consumer = consumer_for(args, args.group, "earliest")
    consumer.subscribe([RAW])
    headers = {"User-Agent": f"TheEditBetweenKafkaRevisions/1.0 ({args.contact})"}
    next_global = 0.0
    next_group = {True: 0.0, False: 0.0}
    next_commit = time.monotonic() + 2
    dirty = False
    produced = 0
    received = malformed = 0
    groups = {True: Counter(), False: Counter()}
    next_summary = time.monotonic() + 60
    LOGGER.info("Sampling %s and publishing to %s as group %s", RAW, REVISIONS, args.group)
    try:
        while args.limit is None or produced < args.limit:
            message = next_message(consumer)
            if message is not None:
                received += 1
                try:
                    event = decode_event(message.value())
                except (ValueError, TypeError, RecursionError):
                    LOGGER.warning("Discarded malformed raw event at %s:%s", message.partition(), message.offset())
                    malformed += 1
                    event = None
                pair = revision_pair(event)
                now = time.monotonic()
                if pair:
                    counts = groups[event["bot"]]
                    counts["eligible"] += 1
                    if now < max(next_global, next_group[event["bot"]]):
                        counts["cooldown_skipped"] += 1
                    else:
                        counts["attempted"] += 1
                        result, backoff = enrich(pair, headers, include_excerpts=True)
                        record = enriched_record(event, pair, result, RAW, message.partition(), message.offset(), "live")
                        publisher.publish(REVISIONS, message.key() or event_key(event), record, event_time_ms(event))
                        produced += 1
                        counts[result["status"]] += 1
                        if result["status"] == "fetched" and result.get("size_band") in BANDS:
                            counts["prose"] += 1
                        now = time.monotonic()
                        gap = max(120, result.get("retry_after_seconds", 120)) if backoff else args.request_gap
                        next_global = now + gap
                        next_group[event["bot"]] = now + args.group_gap
                        LOGGER.info("Revision %s: %s%s", pair["new_revision"], result["status"],
                                    f" ({result['error']})" if "error" in result else "")
                        if backoff:
                            LOGGER.warning("Pausing comparisons for %s seconds", gap)
                consumer.store_offsets(message=message)
                dirty = True
            if dirty and time.monotonic() >= next_commit:
                commit_offsets(consumer)
                dirty = False
                next_commit = time.monotonic() + 2
            if time.monotonic() >= next_summary:
                log_sampling_counts(received, malformed, groups)
                next_summary = time.monotonic() + 60
    finally:
        try:
            if dirty:
                commit_offsets(consumer)
        finally:
            consumer.close()
            log_sampling_counts(received, malformed, groups)


def commit_offsets(consumer):
    result = consumer.commit(asynchronous=False)
    for partition in result or ():
        if partition.error is not None:
            raise KafkaException(partition.error)


def replay_comparison(comparison):
    if not isinstance(comparison, dict) or comparison.get("status") not in ("fetched", "failed"):
        raise ValueError("comparison must have fetched or failed status")
    if comparison["status"] == "failed":
        if not isinstance(comparison.get("error"), str) or not comparison["error"]:
            raise ValueError("failed comparison must include an error")
        return
    if any(type(comparison.get(field)) is not int or comparison[field] < 0 for field in ("removed_words", "added_words")):
        raise ValueError("fetched comparison must include nonnegative word counts")
    if comparison.get("size_band") not in (*BANDS, None):
        raise ValueError("unknown comparison size band")
    if any(not isinstance(comparison.get(field), str) for field in ("before", "after")):
        raise ValueError("fetched comparison must include before and after text")


def replay(args):
    publisher = Publisher(args.bootstrap)
    rows = 0
    with args.file.open(encoding="utf-8") as fixture:
        for line_number, line in enumerate(fixture, 1):
            if not line.strip():
                continue
            try:
                row = decode_event(line)
                event = row.get("event")
                if not wikipedia_event(event):
                    raise ValueError("not a Wikipedia event")
                pair = revision_pair(event) if "comparison" in row else None
                if "comparison" in row:
                    if pair is None:
                        raise ValueError("no eligible revision pair")
                    replay_comparison(row["comparison"])
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"Replay line {line_number}: {exc}") from exc
            key = event_key(event)
            partition, offset = publisher.publish(REPLAY_RAW, key, event)
            if pair:
                record = enriched_record(event, pair, row["comparison"], REPLAY_RAW, partition, offset, "replay")
                publisher.publish(REPLAY_REVISIONS, key, record)
            rows += 1
            if args.delay:
                time.sleep(args.delay)
    LOGGER.info("Replayed %s raw events", rows)


def inspect_topic(args):
    consumer = consumer_for(args, args.group or f"wiki-inspect-{time.time_ns()}", args.offset)
    consumer.subscribe([args.topic])
    deadline = time.monotonic() + args.timeout
    count = 0
    try:
        while count < args.limit and time.monotonic() < deadline:
            message = next_message(consumer)
            if message is None:
                continue
            key = message.key()
            record = {
                "topic": message.topic(),
                "partition": message.partition(),
                "offset": message.offset(),
                "key": key.decode("utf-8", errors="replace") if key is not None else None,
            }
            value = message.value()
            try:
                record["value"] = decode_json(value) if value is not None else None
            except (ValueError, TypeError, RecursionError) as exc:
                record["value"] = value.decode("utf-8", errors="replace")
                record["value_error"] = str(exc)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            count += 1
    finally:
        consumer.close()
    if count < args.limit:
        raise TimeoutError(f"Received {count} of {args.limit} requested records from {args.topic}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description="Wikimedia Kafka ingestion and replay")
    parser.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:19092"))
    sub = parser.add_subparsers(dest="command", required=True)
    live = sub.add_parser("ingest")
    live.add_argument("--cursor", type=Path, default=Path(__file__).resolve().parent / ".state/recentchange.id")
    live.add_argument("--limit", type=positive_int)
    live.set_defaults(run=ingest)
    revisions = sub.add_parser("enrich")
    revisions.add_argument("--group", default="wiki-revisions-v1")
    revisions.add_argument("--request-gap", type=positive_int, default=2)
    revisions.add_argument("--group-gap", type=positive_int, default=6)
    revisions.add_argument("--limit", type=positive_int)
    revisions.set_defaults(run=revision_worker)
    for command in (live, revisions):
        command.add_argument("--contact", default=os.environ.get("WIKIMEDIA_CONTACT", CONTACT))
    fixtures = sub.add_parser("replay")
    fixtures.add_argument("--file", type=Path, default=Path(__file__).with_name("replay.jsonl"))
    fixtures.add_argument("--delay", type=float, default=0.1)
    fixtures.set_defaults(run=replay)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("topic", choices=(RAW, REVISIONS, REPLAY_RAW, REPLAY_REVISIONS))
    inspect.add_argument("--group")
    inspect.add_argument("--offset", choices=("earliest", "latest"), default="earliest")
    inspect.add_argument("--limit", type=positive_int, default=5)
    inspect.add_argument("--timeout", type=positive_int, default=30)
    inspect.set_defaults(run=inspect_topic)
    args = parser.parse_args()
    if hasattr(args, "contact") and (not args.contact.strip() or any(char in args.contact for char in "\r\n")):
        parser.error("--contact must be a nonempty single line")
    if hasattr(args, "delay") and (not math.isfinite(args.delay) or args.delay < 0):
        parser.error("--delay must be zero or greater")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        args.run(args)
    except KeyboardInterrupt:
        return 0
    except (KafkaException, DeliveryTimeout, OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
