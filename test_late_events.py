import json
import time
from datetime import datetime, timedelta, timezone
from kafka import KafkaProducer

KAFKA_SERVER = "localhost:9092"
RAW_TOPIC = "wikimedia-raw"


def iso_utc(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_edit(event_time, rev_new, title="Test Page", bot=False, server="en.wikipedia.org", event_type="edit", namespace=0, comment="test edit"):
    return json.dumps({
        "meta": {
            "dt": iso_utc(event_time),
            "id": f"test-{rev_new}",
        },
        "server_name": server,
        "type": event_type,
        "namespace": namespace,
        "bot": bot,
        "title": title,
        "page_id": 999999,
        "user": "TestUser",
        "comment": comment,
        "revision": {
            "old": rev_new - 1,
            "new": rev_new,
        },
        "length": {
            "old": 500,
            "new": 620,
        },
    })


def main():
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_SERVER,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: v.encode("utf-8"),
    )

    now = datetime.now(timezone.utc)
    base_rev = int(time.time())

    # 1. Invalid JSON -> should go to wikimedia-invalid
    print("1. Sending malformed JSON (expect DLQ: invalid JSON)...")
    producer.send(RAW_TOPIC, key="test:bad", value="THIS_IS_NOT_JSON")

    # 2. Non-English edit -> should go to wikimedia-invalid
    print("2. Sending French Wikipedia edit (expect DLQ: not enwiki article edit)...")
    producer.send(RAW_TOPIC, key="fr.wikipedia.org:1", value=make_edit(now, base_rev + 1, title="Page FR", server="fr.wikipedia.org"))

    # 3. Normal current edit -> sets watermark near 'now'
    print("3. Sending current English edit (on time)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org:999999", value=make_edit(now, base_rev + 2, title="Watermark Test Page", bot=False))

    # 4. Duplicate of event #3 -> should be counted only once
    print("4. Sending duplicate of event #3 (expect deduplicated)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org:999999", value=make_edit(now, base_rev + 2, title="Watermark Test Page", bot=False))

    # 5. Bot edit 30s later on the same page -> should group with #3 in a 2-min session window
    print("5. Sending bot edit on the same page (expect session burst with edit_count=2)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org:999999", value=make_edit(now + timedelta(seconds=30), base_rev + 3, title="Watermark Test Page", bot=True))

    producer.flush()
    print("Waiting 12 seconds so Spark processes the first batch and advances the watermark...")
    time.sleep(12)

    # 6. Slightly late edit (1 min ago, INSIDE 2-min watermark) -> should be accepted
    one_min_late = now - timedelta(minutes=1)
    print(f"6. Sending 1-min-late edit ({iso_utc(one_min_late)}) -> INSIDE 2-min watermark (should be kept)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org:999999", value=make_edit(one_min_late, base_rev + 4, title="Late OK Page", bot=False, comment="translated from Spanish"))

    # 7. Very late edit (5 min ago, OUTSIDE 2-min watermark) -> should be dropped
    five_min_late = now - timedelta(minutes=5)
    print(f"7. Sending 5-min-late edit ({iso_utc(five_min_late)}) -> OUTSIDE 2-min watermark (should be dropped)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org:999999", value=make_edit(five_min_late, base_rev + 5, title="Too Late Page", bot=False))

    producer.flush()
    producer.close()
    print("\nDone! Check Spark terminal output, output/window_metrics/, and wikimedia-invalid.")


if __name__ == "__main__":
    main()
