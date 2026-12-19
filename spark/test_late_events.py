import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from kafka import KafkaProducer

# Match the unified Docker Kafka setup (127.0.0.1:19092) and replay topic
KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP") or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:19092")
RAW_TOPIC = os.getenv("RAW_TOPIC", "wiki.replay.raw.v1")


def iso_utc(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_edit(event_time, rev_new, title="Test Page", bot=False, server="en.wikipedia.org", event_type="edit", namespace=0, comment="test edit"):
    return json.dumps({
        "meta": {
            "dt": iso_utc(event_time),
            "id": f"late-test-{rev_new}",
        },
        "id": rev_new,
        "wiki": "enwiki" if server == "en.wikipedia.org" else "otherwiki",
        "server_name": server,
        "type": event_type,
        "namespace": namespace,
        "bot": bot,
        "title": title,
        "user": "TestUser",
        "comment": comment,
        "timestamp": int(event_time.timestamp()),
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
    try:
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVER,
            key_serializer=lambda k: k.encode("utf-8"),
            value_serializer=lambda v: v.encode("utf-8"),
        )
    except Exception as e:
        print(f"Could not connect to Kafka at {KAFKA_SERVER}: {e}")
        print("Start Kafka first with: docker compose up -d --wait kafka")
        sys.exit(1)

    now = datetime.now(timezone.utc)
    base_rev = int(time.time())

    # 1. Invalid JSON -> should go to output/invalid_events/ ("invalid JSON")
    print("1. Sending malformed JSON (expect invalid JSON)...")
    producer.send(RAW_TOPIC, key="test:bad", value="THIS_IS_NOT_JSON")

    # 2. Non-English edit -> should go to output/invalid_events/ ("not enwiki article edit")
    print("2. Sending French Wikipedia edit (expect not enwiki article edit)...")
    producer.send(RAW_TOPIC, key="fr.wikipedia.org|0|Page FR", value=make_edit(now, base_rev + 1, title="Page FR", server="fr.wikipedia.org"))

    # 3. Normal current edit -> sets watermark near 'now'
    print("3. Sending current English edit (on time)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Watermark Test Page", value=make_edit(now, base_rev + 2, title="Watermark Test Page", bot=False))

    # 4. Duplicate of event #3 (same meta.id) -> should be counted only once
    print("4. Sending duplicate of event #3 (expect deduplicated)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Watermark Test Page", value=make_edit(now, base_rev + 2, title="Watermark Test Page", bot=False))

    # 5. Bot edit 30s later with underscore title -> groups with #3 in 2-min session window
    print("5. Sending bot edit on the same page with underscore title (expect session burst)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Watermark Test Page", value=make_edit(now + timedelta(seconds=30), base_rev + 3, title="Watermark_Test_Page", bot=True))

    producer.flush()
    print("Waiting 12 seconds so Spark processes the first batch and advances the watermark...")
    time.sleep(12)

    # 6. Slightly late edit (1 min ago, INSIDE 2-min watermark) -> should be kept
    one_min_late = now - timedelta(minutes=1)
    print(f"6. Sending 1-min-late edit ({iso_utc(one_min_late)}) -> INSIDE 2-min watermark (should be kept)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Late OK Page", value=make_edit(one_min_late, base_rev + 4, title="Late OK Page", bot=False, comment="translated from Spanish"))

    # 7. Very late edit (5 min ago, OUTSIDE 2-min watermark) -> should be dropped
    five_min_late = now - timedelta(minutes=5)
    print(f"7. Sending 5-min-late edit ({iso_utc(five_min_late)}) -> OUTSIDE 2-min watermark (should be dropped)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Too Late Page", value=make_edit(five_min_late, base_rev + 5, title="Too Late Page", bot=False))

    # 8. Future nudge (+4 min) so the 2-min watermark closes the session window from #3 + #5
    future_time = now + timedelta(minutes=4)
    print(f"8. Sending +4-min edit ({iso_utc(future_time)}) to close the session window...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Close Session Page", value=make_edit(future_time, base_rev + 6, title="Close Session Page", bot=False))

    producer.flush()
    producer.close()
    print(f"\nDone! Sent test events to {RAW_TOPIC} on {KAFKA_SERVER}.")
    print("Check Spark terminal output and output/invalid_events/, output/window_metrics/.")


if __name__ == "__main__":
    main()
