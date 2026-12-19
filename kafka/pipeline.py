import argparse
import hashlib
import json
import logging
import os
import re
import signal
import sys
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_diff import STREAM, enrich

RAW = "wiki.recentchange.raw.v1"
REVISIONS = "wiki.recentchange.revisions.v1"
REPLAY_RAW = "wiki.replay.raw.v1"
REPLAY_REVISIONS = "wiki.replay.revisions.v1"
CONTACT = "https://github.com/MartaTeo/Project_Live_API_Wikipedia"
WIKI_HOST = re.compile(r"(?!www\.|test\.|test2\.|nostalgia\.|nost\.|sep11\.|ten\.)[a-z0-9-]+\.wikipedia\.org\Z")
LOGGER = logging.getLogger("wikipedia-kafka")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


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
    if not isinstance(title, str) or not title.strip():
        return f"{host}|event|{event_identity(event)}".encode("utf-8")
    namespace = event.get("namespace")
    namespace = namespace if type(namespace) is int else "unknown"
    title = " ".join(title.replace("_", " ").split())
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
    return timestamp * 1000 if type(timestamp) is int and timestamp > 0 else None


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
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield event_type, identifier, "\n".join(data)
            event_type, identifier, data = "message", None, []
            continue
        field, separator, value = line.partition(":")
        if not separator:
            continue
        value = value.removeprefix(" ")
        if field == "event":
            event_type = value
        elif field == "id" and "\x00" not in value:
            identifier = value
        elif field == "data":
            data.append(value)


def save_cursor(path, identifier):
    if not identifier:
        return
    staging = path.with_suffix(".tmp")
    staging.write_text(identifier, encoding="utf-8")
    staging.replace(path)


def ingest(args):
    publisher = Publisher(args.bootstrap)
    args.cursor.parent.mkdir(parents=True, exist_ok=True)
    cursor = args.cursor.read_text(encoding="utf-8").strip() if args.cursor.exists() else ""
    produced = 0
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
                    delay = 1
                    if kind == "error":
                        raise OSError("Wikimedia returned an SSE error")
                    if kind == "message":
                        try:
                            event = json.loads(data)
                        except ValueError:
                            LOGGER.warning("Discarded a malformed Wikimedia payload")
                            event = None
                        if wikipedia_event(event):
                            publisher.publish(RAW, event_key(event), event, event_time_ms(event))
                            produced += 1
                            if produced == 1 or produced % 100 == 0:
                                LOGGER.info("Acknowledged %s events on %s", produced, RAW)
                    if identifier:
                        save_cursor(args.cursor, identifier)
                        cursor = identifier
                    if args.limit is not None and produced >= args.limit:
                        return
                LOGGER.warning("Wikimedia closed the connection")
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            retry_after = exc.headers.get("Retry-After", "")
            delay = max(delay, int(retry_after) if retry_after.isdigit() else 30)
            LOGGER.warning("Wikimedia returned HTTP %s; reconnecting in %s seconds", exc.code, delay)
        except (URLError, HTTPException, OSError) as exc:
            if getattr(exc, "filename", None) is not None:
                raise
            LOGGER.warning("Wikimedia connection interrupted: %s", exc)
        time.sleep(delay)
        retry = min(delay * 2, 60)


def revision_pair(event):
    if (
        event.get("server_name") != "en.wikipedia.org"
        or event.get("namespace") != 0
        or event.get("type") != "edit"
        or type(event.get("bot")) is not bool
    ):
        return None
    ids = event.get("revision")
    if not isinstance(ids, dict):
        return None
    old, new = ids.get("old"), ids.get("new")
    if any(type(value) is not int or value <= 0 for value in (old, new)) or old == new:
        return None
    return {"old_revision": old, "new_revision": new}


def enriched_record(event, pair, result, topic, partition, offset, source):
    return {
        "schema_version": 1,
        "source": source,
        "event_id": event_identity(event),
        "server_name": event["server_name"],
        "namespace": event.get("namespace"),
        "title": event.get("title"),
        "timestamp": event.get("timestamp"),
        "bot": event.get("bot"),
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
    LOGGER.info("Sampling %s and publishing to %s as group %s", RAW, REVISIONS, args.group)
    try:
        while args.limit is None or produced < args.limit:
            message = next_message(consumer)
            if message is not None:
                event = json.loads(message.value())
                pair = revision_pair(event)
                now = time.monotonic()
                if pair and now >= max(next_global, next_group[event["bot"]]):
                    result, backoff = enrich(pair, headers, include_excerpts=True)
                    record = enriched_record(event, pair, result, RAW, message.partition(), message.offset(), "live")
                    publisher.publish(REVISIONS, message.key(), record, event_time_ms(event))
                    produced += 1
                    now = time.monotonic()
                    next_global = now + (120 if backoff else args.request_gap)
                    next_group[event["bot"]] = now + args.group_gap
                    LOGGER.info("Revision %s: %s%s", pair["new_revision"], result["status"],
                                f" ({result['error']})" if "error" in result else "")
                    if backoff:
                        LOGGER.warning("Pausing comparisons for 120 seconds")
                consumer.store_offsets(message=message)
                dirty = True
            if dirty and time.monotonic() >= next_commit:
                commit_offsets(consumer)
                dirty = False
                next_commit = time.monotonic() + 2
    finally:
        try:
            if dirty:
                commit_offsets(consumer)
        finally:
            consumer.close()


def commit_offsets(consumer):
    result = consumer.commit(asynchronous=False)
    for partition in result or ():
        if partition.error is not None:
            raise KafkaException(partition.error)


def replay(args):
    publisher = Publisher(args.bootstrap)
    rows = 0
    with args.file.open(encoding="utf-8") as fixture:
        for line in fixture:
            if not line.strip():
                continue
            row = json.loads(line)
            event = row["event"]
            if not wikipedia_event(event):
                raise ValueError(f"Replay row {rows + 1} is not a Wikipedia event")
            key = event_key(event)
            pair = revision_pair(event) if "comparison" in row else None
            if "comparison" in row and pair is None:
                raise ValueError(f"Replay row {rows + 1} has no eligible revision pair")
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
            print(json.dumps({
                "topic": message.topic(),
                "partition": message.partition(),
                "offset": message.offset(),
                "key": message.key().decode("utf-8") if message.key() else None,
                "value": json.loads(message.value()),
            }, ensure_ascii=False), flush=True)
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
    if hasattr(args, "delay") and args.delay < 0:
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
