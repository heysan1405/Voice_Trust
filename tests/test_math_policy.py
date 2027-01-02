"""Tests for the VoiceTrust decision policy."""

import math
import unittest

import numpy as np

from signal_math.policy import decide
from contracts import Result


class TestDecisionPolicy(unittest.TestCase):

    def test_valid_match(self):
        result = decide(0.85, 0.80, "clear", "test-model")

        self.assertIsInstance(result, Result)
        self.assertEqual(result.status, "match")
        self.assertEqual(result.score, 0.85)

    def test_valid_no_match(self):
        result = decide(0.60, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "no_match")

    def test_score_equal_to_threshold(self):
        result = decide(0.80, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "match")

    def test_suspected_spoof(self):
        result = decide(0.95, 0.80, "suspect", "test-model")

        self.assertEqual(result.status, "suspected_spoof")
        self.assertIsNone(result.score)

    def test_unknown_spoof(self):
        result = decide(0.95, 0.80, "unknown", "test-model")

        self.assertEqual(result.status, "unverified")
        self.assertIsNone(result.score)

    def test_invalid_spoof_value(self):
        result = decide(0.95, 0.80, "invalid", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_missing_score(self):
        result = decide(None, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "unverified")
        self.assertIsNone(result.score)

    def test_nan_score(self):
        result = decide(math.nan, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_infinite_score(self):
        result = decide(math.inf, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_out_of_range_score(self):
        result = decide(1.5, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_missing_threshold(self):
        result = decide(0.90, None, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_nan_threshold(self):
        result = decide(0.90, math.nan, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_infinite_threshold(self):
        result = decide(0.90, math.inf, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_out_of_range_threshold(self):
        result = decide(0.90, 1.5, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_boolean_score_rejected(self):
        result = decide(True, 0.80, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_boolean_threshold_rejected(self):
        result = decide(0.90, True, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_numpy_float32_score(self):
        result = decide(np.float32(0.85), np.float32(0.80),
                        "clear", "test-model")

        self.assertEqual(result.status, "match")
        self.assertIs(type(result.score), float)

    def test_numpy_float64_score(self):
        result = decide(np.float64(0.60), np.float64(0.80),
                        "clear", "test-model")

        self.assertEqual(result.status, "no_match")
        self.assertIs(type(result.score), float)

    def test_numpy_integer_score(self):
        result = decide(np.int64(1), np.float64(0.80),
                        "clear", "test-model")

        self.assertEqual(result.status, "match")
        self.assertIs(type(result.score), float)

    def test_numpy_boolean_score_rejected(self):
        result = decide(np.bool_(True), 0.80, "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_numpy_boolean_threshold_rejected(self):
        result = decide(0.90, np.bool_(True), "clear", "test-model")

        self.assertEqual(result.status, "unverified")

    def test_missing_model_rejected(self):
        with self.assertRaises(ValueError):
            decide(0.90, 0.80, "clear", "")


if __name__ == "__main__":
    unittest.main()
