"""
Live Kafka test producer to watch malformed JSON, deduplication, late events
(inside vs outside the 2-minute watermark), and 2-minute session bursts.

Note: By default this sends synthetic test events to wiki.replay.raw.v1.
Reset the replay topic (or recreate Kafka volumes) afterwards if you want
the clean 6-event fixture back.

Run while spark/spark_streaming.py is running on the same RAW_TOPIC:
    python3 spark/test_late_events.py
"""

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

    # Start 6 minutes in the past so the "+5 min" test events are not rejected as future-dated
    now = datetime.now(timezone.utc) - timedelta(minutes=6)
    base_rev = int(time.time())

    # ------------------------------------------------------------
    # Batch 1: bad JSON, non-English edit, and a 2-edit session [now, now + 2m30s)
    # After Spark processes this batch, the 2-min watermark moves to (now + 30s) - 2m = now - 1m30s
    # ------------------------------------------------------------
    print("1. Sending malformed JSON (expect invalid JSON)...")
    producer.send(RAW_TOPIC, key="test:bad", value="THIS_IS_NOT_JSON")

    print("2. Sending French Wikipedia edit (expect not enwiki article edit)...")
    producer.send(RAW_TOPIC, key="fr.wikipedia.org|0|Page FR", value=make_edit(now, base_rev + 1, title="Page FR", server="fr.wikipedia.org"))

    print(f"3. Sending current English edit at {iso_utc(now)} (on time)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Watermark Test Page", value=make_edit(now, base_rev + 2, title="Watermark Test Page", bot=False))

    print("4. Sending duplicate of event #3 (expect deduplicated)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Watermark Test Page", value=make_edit(now, base_rev + 2, title="Watermark Test Page", bot=False))

    session_second_time = now + timedelta(seconds=30)
    print(f"5. Sending bot edit at {iso_utc(session_second_time)} with underscore title -> session [T, T+2m30s)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Watermark Test Page", value=make_edit(session_second_time, base_rev + 3, title="Watermark_Test_Page", bot=True))

    producer.flush()
    print("Waiting 15 seconds so Spark finishes batch 1 and advances the watermark to T - 1m30s...")
    time.sleep(15)

    # ------------------------------------------------------------
    # Batch 2: test late events (1 min late vs 5 min late) and push watermark past session.end
    # Event #8 at T + 5m pushes the 2-min watermark to T + 3m00s, which is > session.end (T + 2m30s)
    # ------------------------------------------------------------
    one_min_late = now - timedelta(minutes=1)
    print(f"6. Sending 1-min-late edit ({iso_utc(one_min_late)}) -> INSIDE watermark (T-1m > T-1m30s, should be KEPT)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Late OK Page", value=make_edit(one_min_late, base_rev + 4, title="Late OK Page", bot=False, comment="translated from Spanish"))

    five_min_late = now - timedelta(minutes=5)
    print(f"7. Sending 5-min-late edit ({iso_utc(five_min_late)}) -> OUTSIDE watermark (T-5m < T-1m30s, should be DROPPED)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Too Late Page", value=make_edit(five_min_late, base_rev + 5, title="Too Late Page", bot=False))

    future_time = now + timedelta(minutes=5)
    print(f"8. Sending +5-min edit ({iso_utc(future_time)}) -> moves watermark to T+3m (> T+2m30s)...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Close Session Page", value=make_edit(future_time, base_rev + 6, title="Close Session Page", bot=False))

    producer.flush()
    print("Waiting 15 seconds so Spark commits the new watermark (T + 3m)...")
    time.sleep(15)

    # ------------------------------------------------------------
    # Batch 3: tiny follow-up event so Spark runs the post-watermark batch and emits the closed session
    # ------------------------------------------------------------
    nudge_time = now + timedelta(minutes=5, seconds=10)
    print(f"9. Sending follow-up edit ({iso_utc(nudge_time)}) so append-mode session query emits the closed burst...")
    producer.send(RAW_TOPIC, key="en.wikipedia.org|0|Close Session Page", value=make_edit(nudge_time, base_rev + 7, title="Close Session Page", bot=False))

    producer.flush()
    producer.close()
    print(f"\nDone! Sent 9 test events to {RAW_TOPIC} on {KAFKA_SERVER}.")
    print("Check Spark terminal output and output/invalid_events/, output/window_metrics/latest_sessions.json.")


if __name__ == "__main__":
    main()
