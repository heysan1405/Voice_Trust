from dataclasses import asdict
import json
import unittest
from contracts import Result

class ContractTests(unittest.TestCase):
    def test_pending_json(self):
        r = Result("unverified", None, "unknown", "demo-v1")
        self.assertEqual(json.loads(json.dumps(asdict(r)))["status"], "unverified")

    def test_completed(self):
        Result("match", 0.87, "clear", "fixture")
        Result("no_match", -0.1, "clear", "fixture")
        Result("suspected_spoof", 0.99, "suspect", "fixture")

    def test_no_unsafe_match(self):
        for score, spoof in [(None, "clear"), (0.9, "unknown"), (1, "suspect"),
                             (1.1, "clear"), (float("nan"), "clear"), (True, "clear")]:
            with self.subTest(score=score, spoof=spoof), self.assertRaises(ValueError):
                Result("match", score, spoof, "fixture")

    def test_inconsistent_states(self):
        for status, spoof in [("ok","clear"), ("suspected_spoof","unknown"),
                              ("unverified","suspect"), ("no_match","unknown")]:
            with self.assertRaises(ValueError):
                Result(status, 0.4, spoof, "fixture")
