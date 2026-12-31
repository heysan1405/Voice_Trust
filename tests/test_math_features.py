import unittest

import numpy as np

from signal_math.pipeline import prepare, features


class TestFeatures(unittest.TestCase):

    def setUp(self):
        self.rate = 16000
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

    def test_constant_signal(self):
        pcm = np.full(64000, 0.2)
        x = prepare(pcm, self.rate)
        result = features(x)

        self.assertEqual(result.shape, (64,))
        self.assertTrue(np.isfinite(result).all())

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


if __name__ == "__main__":
    unittest.main()