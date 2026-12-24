import json
import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confluent_kafka import TopicPartition

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline


@unittest.skipUnless(os.getenv("KAFKA_BROKER_TEST") == "1", "Set KAFKA_BROKER_TEST=1 to publish the replay fixture")
class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            bootstrap=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:19092"),
            file=Path(pipeline.__file__).with_name("replay.jsonl"), delay=0,
        )
        self.consumer = pipeline.consumer_for(self.args, f"kafka-test-{time.time_ns()}", "earliest")
        self.addCleanup(self.consumer.close)

    def read_at(self, topic, partition, offset):
        self.consumer.assign([TopicPartition(topic, partition, offset)])
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            message = pipeline.next_message(self.consumer)
            if message is not None and (message.topic(), message.partition(), message.offset()) == (topic, partition, offset):
                return message
        self.fail(f"No record received at {topic}:{partition}:{offset}")

    def test_topics_and_replay_delivery(self):
        metadata = self.consumer.list_topics(timeout=10)
        for topic in (pipeline.RAW, pipeline.REVISIONS, pipeline.REPLAY_RAW, pipeline.REPLAY_REVISIONS):
            with self.subTest(topic=topic):
                self.assertIn(topic, metadata.topics)
                self.assertIsNone(metadata.topics[topic].error)
                self.assertEqual(len(metadata.topics[topic].partitions), 3)

        publisher = pipeline.Publisher(self.args.bootstrap)
        acknowledgements = []

        def publish(topic, key, payload, timestamp=None):
            partition, offset = publisher.publish(topic, key, payload, timestamp)
            acknowledgements.append((topic, partition, offset, key, payload))
            return partition, offset

        with patch.object(pipeline, "Publisher") as factory:
            factory.return_value.publish.side_effect = publish
            pipeline.replay(self.args)

        raw = {}
        revisions = []
        for topic, partition, offset, key, payload in acknowledgements:
            message = self.read_at(topic, partition, offset)
            self.assertEqual(message.key(), key)
            value = json.loads(message.value())
            self.assertEqual(value, payload)
            if topic == pipeline.REPLAY_RAW:
                raw[(topic, partition, offset)] = (key, value)
            else:
                revisions.append((key, value))

        self.assertEqual(len(raw), 6)
        self.assertEqual(len(revisions), 2)
        self.assertEqual({value["bot"] for _, value in revisions}, {True, False})
        self.assertEqual(len({key for key, _ in revisions}), 1)
        for key, revision in revisions:
            coordinates = (revision["upstream_topic"], revision["upstream_partition"], revision["upstream_offset"])
            raw_key, event = raw[coordinates]
            self.assertEqual(key, raw_key)
            self.assertEqual(revision["event_id"], pipeline.event_identity(event))
            self.assertEqual(revision["timestamp"], event["timestamp"])
            self.assertEqual(revision["user"], event.get("user"))
            self.assertEqual(revision["comment"], event.get("comment"))
            self.assertEqual(revision["status"], "fetched")
            self.assertEqual(revision["size_band"], "8–24")


if __name__ == "__main__":
    unittest.main()
