import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import stream_diff as stream


class StreamDiffTests(unittest.TestCase):
    def setUp(self):
        self.detector = stream.load_diff_detector()
        self.assertEqual(self.detector[1:3], ("diff-v1", 0.66))

    def test_replay(self):
        fixture = stream.ROOT.parent / "kafka/replay.jsonl"
        rows = []
        for line in fixture.read_text().splitlines():
            item = json.loads(line)
            if "comparison" in item:
                event, pair = item["event"], item["comparison"]
                rows.append(dict(event_ts=event["meta"]["dt"], bot=event["bot"],
                                 new_revision=event["revision"]["new"], size_band=pair["size_band"],
                                 before_clean_text=pair["before"], after_clean_text=pair["after"],
                                 ai_score=0.5))
        with TemporaryDirectory() as folder:
            source, target = Path(folder) / "in", Path(folder) / "out"
            stream.write(source / stream.SCORES, rows)
            stream.write(source / stream.SCORES.parent / "batch_0.jsonl", rows)
            stream.write(source / stream.BATCHES, [{"batch_id": 0}])
            stream.write(source / stream.DRIFT, {"model_version": "tfidf-v1"})
            stream.write(source / stream.WINDOWS, [{"window": {"start": "2026-01-01T14:00:00Z"},
                                                   "status": "closed", "avg_ai_score": 0.5}])
            cache = {}
            for _ in range(2):
                self.assertEqual(stream.refresh(source, target, self.detector, cache), 2)
            result = stream.read(target / stream.SCORES, [])
            self.assertEqual([r["diff_score"] for r in result], [0.001, 0.997])
            self.assertEqual([r["ai_score"] for r in result], [0.5, 0.5])
            self.assertTrue(result[1]["diff_explanation"]["top_structural_features"])
            self.assertEqual(stream.read(source / stream.SCORES, []), rows)
            windows = stream.read(target / stream.WINDOWS, [])
            self.assertEqual(len(windows), 3)
            self.assertTrue(all(w["status"] == "closed" for w in windows))
            report = stream.read(target / stream.DRIFT, {})
            self.assertEqual(report["model_version"], "tfidf-v1")
            self.assertEqual(report["track_b"]["high_scoring_bot_anomaly_count"], 1)
            self.assertEqual(stream.read(target / stream.BATCHES, [])[0]["diff_scored"], 2)

    def test_skipped_edits(self):
        for before, after, reason in [("", "new", "missing_before_or_after_prose"),
                                      ("old", "", "missing_before_or_after_prose"),
                                      ("same", "same", "unchanged_prose")]:
            row = stream.score(dict(before_clean_text=before, after_clean_text=after),
                               *self.detector[:3], {})
            self.assertIsNone(row["diff_score"])
            self.assertEqual(row["diff_skip_reason"], reason)


if __name__ == "__main__":
    unittest.main()
