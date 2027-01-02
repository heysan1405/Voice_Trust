"""Tests for VoiceTrust statistical evaluation utilities."""

import unittest

import numpy as np

from signal_math.evaluation import (
    false_accept_rate,
    false_reject_rate,
    equal_error_rate,
    calibrate_threshold,
)


class TestEvaluation(unittest.TestCase):

    def setUp(self):
        self.genuine = np.array([0.90, 0.85, 0.80, 0.75])
        self.impostor = np.array([0.20, 0.30, 0.40, 0.80])

    def test_false_accept_rate(self):
        self.assertEqual(
            false_accept_rate(self.impostor, 0.80), 0.25
        )

    def test_false_reject_rate(self):
        self.assertEqual(
            false_reject_rate(self.genuine, 0.80), 0.25
        )

    def test_rates_at_low_threshold(self):
        self.assertEqual(
            false_accept_rate(self.impostor, -1.0), 1.0
        )
        self.assertEqual(
            false_reject_rate(self.genuine, -1.0), 0.0
        )

    def test_rates_at_high_threshold(self):
        self.assertEqual(
            false_accept_rate(self.impostor, 1.0), 0.0
        )
        self.assertEqual(
            false_reject_rate(self.genuine, 1.0), 1.0
        )

    def test_equal_error_rate_returns_valid_values(self):
        eer, threshold = equal_error_rate(
            self.genuine, self.impostor
        )

        self.assertGreaterEqual(eer, 0.0)
        self.assertLessEqual(eer, 1.0)
        self.assertGreaterEqual(threshold, -1.0)
        self.assertLessEqual(threshold, 1.0)

    def test_equal_error_rate_balanced_example(self):
        genuine = [0.9, 0.8, 0.7, 0.6]
        impostor = [0.1, 0.2, 0.3, 0.8]

        eer, threshold = equal_error_rate(genuine, impostor)

        self.assertAlmostEqual(eer, 0.25)
        self.assertEqual(threshold, 0.7)

    def test_identical_scores_do_not_select_lower_boundary(self):
        for score in (0.4, -1.0):
            genuine = [score] * 4
            impostor = [score] * 4

            eer, threshold = equal_error_rate(genuine, impostor)

            self.assertEqual(eer, 0.5)
            self.assertGreater(threshold, -1.0)
            self.assertEqual(
                calibrate_threshold(genuine, impostor), threshold
            )

    def test_identical_scores_target_far_calibration(self):
        genuine = [0.4] * 4
        impostor = [0.4] * 4

        threshold = calibrate_threshold(
            genuine, impostor, target_far=0.0
        )

        self.assertGreater(threshold, 0.4)
        self.assertLessEqual(threshold, 1.0)
        self.assertEqual(false_accept_rate(impostor, threshold), 0.0)

    def test_identical_maximum_scores_cannot_meet_zero_far(self):
        with self.assertRaises(ValueError):
            calibrate_threshold(
                [1.0, 1.0], [1.0, 1.0], target_far=0.0
            )

    def test_calibrate_threshold_for_target_far(self):
        threshold = calibrate_threshold(
            self.genuine,
            self.impostor,
            target_far=0.25
        )

        self.assertEqual(threshold, 0.75)
        self.assertLessEqual(
            false_accept_rate(self.impostor, threshold), 0.25
        )

    def test_calibrate_threshold_without_target_far(self):
        threshold = calibrate_threshold(
            self.genuine, self.impostor
        )

        _, expected_threshold = equal_error_rate(
            self.genuine, self.impostor
        )

        self.assertEqual(threshold, expected_threshold)

    def test_impossible_target_far_raises_error(self):
        with self.assertRaises(ValueError):
            calibrate_threshold(
                [0.9, 0.8],
                [1.0, 0.2],
                target_far=0.0
            )

    def test_empty_scores_rejected(self):
        with self.assertRaises(ValueError):
            false_accept_rate([], 0.5)

        with self.assertRaises(ValueError):
            false_reject_rate([], 0.5)

    def test_non_finite_scores_rejected(self):
        with self.assertRaises(ValueError):
            false_accept_rate([0.2, np.nan], 0.5)

        with self.assertRaises(ValueError):
            false_reject_rate([0.8, np.inf], 0.5)

    def test_out_of_range_scores_rejected(self):
        with self.assertRaises(ValueError):
            false_accept_rate([0.2, 1.5], 0.5)

        with self.assertRaises(ValueError):
            false_reject_rate([-1.5, 0.8], 0.5)

    def test_invalid_threshold_rejected(self):
        for threshold in (
            None, True, np.bool_(False), np.nan, np.inf, 1.5
        ):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    false_accept_rate(self.impostor, threshold)

    def test_invalid_target_far_rejected(self):
        for target in (
            True, np.bool_(False), -0.1, 1.1, np.nan, np.inf
        ):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    calibrate_threshold(
                        self.genuine,
                        self.impostor,
                        target_far=target
                    )

    def test_two_dimensional_scores_rejected(self):
        with self.assertRaises(ValueError):
            false_accept_rate([[0.2, 0.3]], 0.5)

    def test_numpy_scalar_threshold_supported(self):
        result = false_accept_rate(
            self.impostor, np.float32(0.79)
        )

        self.assertEqual(result, 0.25)


if __name__ == "__main__":
    unittest.main()
