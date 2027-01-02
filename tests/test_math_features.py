import unittest

import numpy as np

from signal_math.pipeline import (
    TARGET_RATE,
    _dmd_features,
    _spectral_features,
    prepare,
    features,
)


class TestFeatures(unittest.TestCase):

    def setUp(self):
        self.rate = TARGET_RATE
        self.t = np.arange(64000) / self.rate

    def test_output_shape_and_dtype(self):
        pcm = np.sin(2 * np.pi * 220 * self.t)
        x = prepare(pcm, self.rate)
        result = features(x)

        self.assertEqual(result.shape, (64,))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())

    def test_repeatability(self):
        pcm = np.sin(2 * np.pi * 220 * self.t)
        x = prepare(pcm, self.rate)

        first = features(x)
        second = features(x)

        np.testing.assert_allclose(first, second)

    def test_two_tone_signal(self):
        pcm = (
            np.sin(2 * np.pi * 220 * self.t)
            + 0.5 * np.sin(2 * np.pi * 440 * self.t)
        )

        x = prepare(pcm, self.rate)
        result = features(x)

        self.assertEqual(result.shape, (64,))
        self.assertTrue(np.isfinite(result).all())

    def test_constant_signal_rejected(self):
        pcm = np.full(64000, 0.2)

        with self.assertRaises(ValueError):
            prepare(pcm, self.rate)

    def test_features_reject_constant_signal(self):
        with self.assertRaises(ValueError):
            features(np.full(64000, 0.2))

    def test_silent_audio_rejected(self):
        with self.assertRaises(ValueError):
            features(np.zeros(64000))

    def test_non_finite_audio_rejected(self):
        x = np.ones(64000)
        x[100] = np.nan

        with self.assertRaises(ValueError):
            features(x)

    def test_short_audio_rejected(self):
        with self.assertRaises(ValueError):
            features(np.ones(16000))

    def test_stereo_audio_rejected(self):
        with self.assertRaises(ValueError):
            features(np.ones((64000, 2)))

    def test_insufficient_active_audio_rejected(self):
        t = np.arange(80000) / self.rate
        pcm = np.zeros(80000)

        # Only 1 second of active audio at each end.
        pcm[:16000] = np.sin(2 * np.pi * 220 * t[:16000])
        pcm[64000:] = np.sin(2 * np.pi * 220 * t[64000:])

        with self.assertRaises(ValueError):
            prepare(pcm, self.rate)

    def test_known_frequency_250_hz(self):
        pcm = np.sin(2 * np.pi * 250 * self.t)
        x = prepare(pcm, self.rate)

        spectral = _spectral_features(x)
        strongest_band = int(np.argmax(spectral[:16]))

        self.assertEqual(strongest_band, 3)

    def test_known_frequency_1000_hz(self):
        pcm = np.sin(2 * np.pi * 1000 * self.t)
        x = prepare(pcm, self.rate)

        spectral = _spectral_features(x)
        strongest_band = int(np.argmax(spectral[:16]))

        self.assertEqual(strongest_band, 8)

    def test_dmd_features_are_repeatable(self):
        pcm = np.sin(2 * np.pi * 220 * self.t)
        x = prepare(pcm, self.rate)

        first = _dmd_features(x)
        second = _dmd_features(x)

        self.assertEqual(first.shape, (32,))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, second)


if __name__ == "__main__":
    unittest.main()
