import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline
from pilot_diff import classify, enrich, prose_words


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "server_name": "en.wikipedia.org", "namespace": 0, "type": "edit",
            "title": "Example", "bot": True, "user": "ExampleBot", "comment": "Update text",
            "revision": {"old": 10, "new": 11}, "timestamp": 1700000000,
            "meta": {"id": "example"},
        }
        self.result = {"status": "fetched", "before": "Old prose", "after": "New prose"}

    def test_revision_pair(self):
        self.assertEqual(pipeline.revision_pair(self.event), {"old_revision": 10, "new_revision": 11})
        for event in (None, [], "invalid", {}, {**self.event, "bot": None},
                      {**self.event, "revision": {"old": 10, "new": 10}},
                      {**self.event, "revision": {"old": False, "new": 11}},
                      {**self.event, "revision": {"old": 10, "new": 2**63}},
                      {**self.event, "namespace": False}, {**self.event, "namespace": 1},
                      {**self.event, "meta": {"domain": "canary"}}):
            with self.subTest(event=event):
                self.assertIsNone(pipeline.revision_pair(event))

    def test_event_identity_and_key(self):
        self.assertEqual(pipeline.event_identity(self.event), "example")
        self.assertEqual(pipeline.event_key({**self.event, "title": "Fixture_Lake"}), b"en.wikipedia.org|0|Fixture Lake")
        self.assertEqual(pipeline.event_key({**self.event, "title": " Fixture  Lake "}), b"en.wikipedia.org|0|Fixture Lake")
        for title in (None, "", "___"):
            self.assertEqual(pipeline.event_key({**self.event, "title": title}), b"en.wikipedia.org|event|example")
        event = {**self.event, "meta": {}, "id": 5}
        self.assertEqual(pipeline.event_identity(event), "en.wikipedia.org:5")
        event.pop("id")
        self.assertEqual(pipeline.event_identity(event), pipeline.event_identity(dict(event)))
        self.assertEqual(len(pipeline.event_identity(event)), 64)

    def test_wikipedia_filter_and_timestamp(self):
        self.assertTrue(pipeline.wikipedia_event(self.event))
        self.assertTrue(pipeline.wikipedia_event({**self.event, "server_name": "zh-min-nan.wikipedia.org"}))
        for host in ("test.wikipedia.org", "www.wikipedia.org", "wikidata.org", "en.wikipedia.org.example.com", None):
            self.assertFalse(pipeline.wikipedia_event({**self.event, "server_name": host}))
        self.assertFalse(pipeline.wikipedia_event({**self.event, "meta": {"domain": "canary"}}))
        self.assertEqual(pipeline.event_time_ms(self.event), 1700000000000)
        for timestamp in (None, False, 0, -1, "1700000000", 1700000000000):
            self.assertIsNone(pipeline.event_time_ms({**self.event, "timestamp": timestamp}))

    def test_strict_json(self):
        for value in (b"{broken", b"[]", b"null", b"{\"x\":NaN}", b"{\"x\":1e9999}", b"{\"x\":\"\\ud800\"}"):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                pipeline.decode_event(value)
        self.assertEqual(pipeline.decode_event(json.dumps(self.event)), self.event)

    def test_sse_parser(self):
        stream = io.BytesIO(b'\xef\xbb\xbfid: first\r\ndata: {\r\ndata: "x": 1}\r\n\r\n'
                            b': heartbeat\n\nid: filtered\n\nid\n\n'
                            b'event: error\ndata: retry\n\ndata: incomplete')
        self.assertEqual(list(pipeline.event_stream(stream)), [
            ("message", "first", '{\n"x": 1}'), ("cursor", "filtered", ""),
            ("cursor", "", ""), ("error", None, "retry"),
        ])

    def test_retry_after(self):
        self.assertEqual(pipeline.retry_after_seconds("120"), 120)
        self.assertEqual(pipeline.retry_after_seconds("Wed, 01 Jan 2000 00:00:00 GMT"), 0)
        self.assertEqual(pipeline.retry_after_seconds("invalid"), 30)

    def test_cursor_advances_only_after_acknowledgement(self):
        with TemporaryDirectory() as folder:
            cursor = Path(folder) / "recentchange.id"
            cursor.write_text("previous", encoding="utf-8")
            args = SimpleNamespace(bootstrap="unused", contact="test", cursor=cursor, limit=1)
            data = ("id: filtered\ndata: []\n\nid: delivered\ndata: " + json.dumps(self.event) + "\n\n").encode()
            with patch.object(pipeline, "Publisher") as publisher, \
                    patch.object(pipeline, "urlopen", return_value=io.BytesIO(data)) as urlopen:
                publisher.return_value.publish.side_effect = RuntimeError("delivery failed")
                with self.assertRaises(RuntimeError):
                    pipeline.ingest(args)
                self.assertEqual(cursor.read_text(), "filtered")
                self.assertEqual(urlopen.call_args.args[0].get_header("Last-event-id"), "previous")
            with patch.object(pipeline, "Publisher") as publisher, \
                    patch.object(pipeline, "urlopen", return_value=io.BytesIO(data)) as urlopen:
                pipeline.ingest(args)
                publisher.return_value.publish.assert_called_once()
                self.assertEqual(cursor.read_text(), "delivered")
                self.assertEqual(urlopen.call_args.args[0].get_header("Last-event-id"), "filtered")
            self.assertFalse(cursor.with_suffix(".tmp").exists())
            pipeline.save_cursor(cursor, "")
            self.assertEqual(cursor.read_text(), "")

    def test_publisher_acknowledgement(self):
        with patch.object(pipeline, "Producer") as producer:
            client = producer.return_value
            delivery = Mock()
            delivery.partition.return_value = 1
            delivery.offset.return_value = 25
            client.produce.side_effect = lambda *args, **kwargs: kwargs["on_delivery"](None, delivery)
            client.flush.return_value = 0
            publisher = pipeline.Publisher("unused")
            self.assertEqual(publisher.publish(pipeline.RAW, b"key", self.event, 1700000000000), (1, 25))
            self.assertTrue(producer.call_args.args[0]["enable.idempotence"])
            self.assertEqual(producer.call_args.args[0]["acks"], "all")
            self.assertEqual(client.produce.call_args.kwargs["timestamp"], 1700000000000)
            client.produce.side_effect = None
            client.flush.return_value = 1
            with self.assertRaises(pipeline.DeliveryTimeout):
                publisher.publish(pipeline.RAW, b"key", self.event)

    def test_enriched_metadata(self):
        pair = pipeline.revision_pair(self.event)
        record = pipeline.enriched_record(self.event, pair, self.result, pipeline.RAW, 1, 25, "live")
        self.assertEqual(record["user"], "ExampleBot")
        self.assertEqual(record["comment"], "Update text")
        self.assertEqual(record["upstream_offset"], 25)
        self.assertEqual(record["upstream_partition"], 1)
        self.assertEqual(record["source"], "live")
        event = {key: value for key, value in self.event.items() if key not in ("user", "comment")}
        record = pipeline.enriched_record(event, pair, self.result, pipeline.REPLAY_RAW, 0, 1, "replay")
        self.assertIsNone(record["user"])
        self.assertIsNone(record["comment"])

    def test_revision_worker_skips_invalid_records(self):
        messages = []
        for offset, value in enumerate((b"{broken", b"[]", None, json.dumps(self.event).encode())):
            message = Mock()
            message.value.return_value = value
            message.error.return_value = None
            message.partition.return_value = 0
            message.offset.return_value = offset
            messages.append(message)
        consumer = Mock()
        consumer.poll.side_effect = messages
        consumer.commit.return_value = []
        args = SimpleNamespace(bootstrap="unused", group="test", contact="test", limit=1, request_gap=2, group_gap=6)
        with patch.object(pipeline, "consumer_for", return_value=consumer), \
                patch.object(pipeline, "Publisher") as publisher, \
                patch.object(pipeline, "enrich", return_value=(self.result, False)) as enrich:
            pipeline.revision_worker(args)
        self.assertEqual([call.kwargs["message"] for call in consumer.store_offsets.call_args_list], messages)
        consumer.commit.assert_called()
        consumer.close.assert_called_once()
        enrich.assert_called_once()
        publisher.return_value.publish.assert_called_once()

    def test_failed_publication_does_not_store_offset(self):
        message = Mock()
        message.value.return_value = json.dumps(self.event).encode()
        message.error.return_value = None
        consumer = Mock()
        consumer.poll.return_value = message
        args = SimpleNamespace(bootstrap="unused", group="test", contact="test", limit=1, request_gap=2, group_gap=6)
        with patch.object(pipeline, "consumer_for", return_value=consumer), \
                patch.object(pipeline, "Publisher") as publisher, \
                patch.object(pipeline, "enrich", return_value=(self.result, False)):
            publisher.return_value.publish.side_effect = RuntimeError("delivery failed")
            with self.assertRaises(RuntimeError):
                pipeline.revision_worker(args)
        consumer.store_offsets.assert_not_called()
        consumer.close.assert_called_once()

    def test_backoff_consumes_without_additional_requests(self):
        messages = []
        for offset, bot in enumerate((True, False, True)):
            message = Mock()
            message.value.return_value = json.dumps({**self.event, "bot": bot}).encode()
            message.error.return_value = None
            message.partition.return_value = 0
            message.offset.return_value = offset
            messages.append(message)
        consumer = Mock()
        consumer.poll.side_effect = [*messages, KeyboardInterrupt()]
        consumer.commit.return_value = []
        args = SimpleNamespace(bootstrap="unused", group="test", contact="test", limit=None, request_gap=2, group_gap=6)
        result = {"status": "failed", "error": "maxlag"}
        with patch.object(pipeline, "consumer_for", return_value=consumer), \
                patch.object(pipeline, "Publisher") as publisher, \
                patch.object(pipeline, "enrich", return_value=(result, True)) as compare, \
                patch.object(pipeline.time, "monotonic", return_value=10):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.revision_worker(args)
        compare.assert_called_once()
        publisher.return_value.publish.assert_called_once()
        record = publisher.return_value.publish.call_args.args[2]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error"], "maxlag")
        self.assertEqual([call.kwargs["message"] for call in consumer.store_offsets.call_args_list], messages)
        consumer.commit.assert_called_once()

    def test_replay_handoff(self):
        args = SimpleNamespace(bootstrap="unused", file=Path(pipeline.__file__).with_name("replay.jsonl"), delay=0)
        with patch.object(pipeline, "Publisher") as publisher:
            publisher.return_value.publish.return_value = (1, 25)
            pipeline.replay(args)
        calls = publisher.return_value.publish.call_args_list
        raw = [call.args for call in calls if call.args[0] == pipeline.REPLAY_RAW]
        revisions = [call.args for call in calls if call.args[0] == pipeline.REPLAY_REVISIONS]
        self.assertEqual(len(raw), 6)
        self.assertEqual(len(revisions), 2)
        self.assertEqual(revisions[0][1], revisions[1][1])
        for _, key, record in revisions:
            self.assertEqual(record["upstream_topic"], pipeline.REPLAY_RAW)
            self.assertEqual(record["upstream_partition"], 1)
            self.assertEqual(record["upstream_offset"], 25)
            self.assertEqual(record["source"], "replay")
            event = next(value for _, raw_key, value in raw if raw_key == key and value["meta"]["id"] == record["event_id"])
            self.assertEqual(record["user"], event["user"])
            self.assertEqual(record["comment"], event["comment"])
            self.assertEqual(record["timestamp"], event["timestamp"])

    def test_invalid_replay_comparison_never_publishes_raw(self):
        with TemporaryDirectory() as folder:
            fixture = Path(folder) / "bad.jsonl"
            fixture.write_text("\n" + json.dumps({"event": self.event, "comparison": {"status": "fetched"}}))
            args = SimpleNamespace(bootstrap="unused", file=fixture, delay=0)
            with patch.object(pipeline, "Publisher") as publisher:
                with self.assertRaisesRegex(ValueError, "Replay line 2"):
                    pipeline.replay(args)
            publisher.return_value.publish.assert_not_called()

    def test_inspector_keeps_malformed_records_visible(self):
        messages = []
        for offset, value in enumerate((b"{broken", json.dumps(self.event).encode(), None)):
            message = Mock()
            message.value.return_value = value
            message.key.return_value = b"key"
            message.error.return_value = None
            message.topic.return_value = pipeline.RAW
            message.partition.return_value = 0
            message.offset.return_value = offset
            messages.append(message)
        consumer = Mock()
        consumer.poll.side_effect = messages
        args = SimpleNamespace(bootstrap="unused", group="test", topic=pipeline.RAW, offset="earliest", timeout=30, limit=3)
        output = io.StringIO()
        with patch.object(pipeline, "consumer_for", return_value=consumer), redirect_stdout(output):
            pipeline.inspect_topic(args)
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(records[0]["value"], "{broken")
        self.assertIn("value_error", records[0])
        self.assertEqual(records[1]["value"], self.event)
        self.assertIsNone(records[2]["value"])
        consumer.close.assert_called_once()


class PilotTests(unittest.TestCase):
    def test_multiline_references(self):
        lines = ["<ref name='citation'>", "This reference body has enough words to look like ordinary prose.",
                 "</ref>", "This article contains a meaningful passage with ten distinct words."]
        words = prose_words(lines)
        self.assertNotIn("reference", words)
        self.assertIn("meaningful", words)

    def test_excerpt_preserves_prose_after_markup(self):
        prose = "This article contains a meaningful passage with several distinct words for analysis."
        body = f'<td class="diff-addedline">|{"x" * 1700}</td><td class="diff-addedline">{prose}</td>'
        result = classify(body, include_excerpts=True)
        self.assertEqual(result["size_band"], "8–24")
        self.assertEqual(result["after"], prose)
        self.assertEqual(result["before"], "")

    def test_unexpected_api_responses_become_failures(self):
        pair = {"old_revision": 10, "new_revision": 11}
        for payload in (b"[]", b"null", b"{broken", b'{"compare":null}', b'{"error":"unexpected"}', b"x" * 500_001):
            with self.subTest(payload=payload[:30]), patch("pilot_diff.urlopen", return_value=io.BytesIO(payload)):
                result, backoff = enrich(pair, {}, include_excerpts=True)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(backoff)
        with patch("pilot_diff.urlopen", side_effect=IncompleteRead(b"partial")):
            result, backoff = enrich(pair, {}, include_excerpts=True)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(backoff)

    def test_api_maxlag_requests_backoff(self):
        payload = io.BytesIO(b'{"error":{"code":"maxlag"}}')
        with patch("pilot_diff.urlopen", return_value=payload):
            result, backoff = enrich({"old_revision": 10, "new_revision": 11}, {}, include_excerpts=True)
        self.assertEqual(result["error"], "maxlag")
        self.assertTrue(backoff)

    def test_api_retry_after_is_retained(self):
        error = HTTPError("https://en.wikipedia.org/w/api.php", 429, "Too Many Requests", {"Retry-After": "180"}, None)
        with patch("pilot_diff.urlopen", side_effect=error):
            result, backoff = enrich({"old_revision": 10, "new_revision": 11}, {}, include_excerpts=True)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["retry_after_seconds"], 180)
        self.assertTrue(backoff)


if __name__ == "__main__":
    unittest.main()
