"""Offline contract checks for the public benchmark clients."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "overlay/tests")]
import batch
import sp4


class Response(list):
    status = 200


class BenchmarkTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(batch.SCHEDULE), 60)
        self.assertEqual(batch.SCHEDULE[:3], [.12, 3, -7])
        for offset in batch.OFFSETS:
            self.assertEqual(batch.SCHEDULE.count(offset), 20)

    def test_synthetic_inputs(self):
        text, media = batch.inputs("DeepSeek-V4.1-Flash-1214", 0)
        self.assertEqual(hashlib.sha256(text).hexdigest(),
                         "b829b9ef5f1e683bd7f2b9f154b44a287414587902962c1501c98bd4079be2c8")
        parts = json.loads(media)["messages"][0]["content"]
        images = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        self.assertEqual(len(images), 43)
        self.assertEqual(len(set(images)), 43)
        self.assertTrue(all(i.startswith("data:image/png;base64,") for i in images))

    def test_stream_gap_must_span_request(self):
        self.assertEqual(sp4.visible_gaps([0, .125, .5, 1], .1, .2), [125, 375])
        with self.assertRaises(RuntimeError):
            sp4.visible_gaps([0, .125], .1, .2)

    @patch("batch.http.client.HTTPConnection")
    def test_only_complete_cold_responses_count(self, conn):
        def probe(cached=0, finish=True, answer="OK"):
            usage = {"prompt_tokens": 24912, "prompt_tokens_details": {"cached_tokens": cached}}
            data = [{"choices": [{"delta": {"content": answer}}]}, {"usage": usage}]
            events = Response(b"data: " + json.dumps(e).encode() for e in data)
            if finish:
                events.append(b"data: [DONE]")
            conn.return_value.getresponse.return_value = events
            return batch.ask(8080, b"{}", 24912)
        start, first, end = probe()
        self.assertLessEqual(start, first)
        self.assertLessEqual(first, end)
        for kwargs in ({"cached": 1}, {"finish": False}, {"answer": "wrong"}):
            with self.assertRaises(RuntimeError):
                probe(**kwargs)


if __name__ == "__main__":
    unittest.main()
