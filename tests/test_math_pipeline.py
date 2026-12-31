
import unittest

import numpy as np

from signal_math.pipeline import prepare


class TestPrepare(unittest.TestCase):

    def test_valid_16khz_audio(self):
        rate = 16000
        pcm = np.sin(2 * np.pi * 220 * np.arange(64000) / rate)

        result = prepare(pcm, rate)

        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.ndim, 1)
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertAlmostEqual(float(np.max(np.abs(result))), 0.95, places=5)

    def test_8khz_resampling(self):
        rate = 8000
        pcm = np.sin(2 * np.pi * 220 * np.arange(32000) / rate)

        result = prepare(pcm, rate)

        self.assertAlmostEqual(len(result), 64000, delta=2)
        self.assertEqual(result.dtype, np.float32)

    def test_silent_audio_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.zeros(64000), 16000)

    def test_short_audio_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.ones(16000), 16000)

    def test_stereo_audio_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.ones((64000, 2)), 16000)

    def test_nan_audio_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.full(64000, np.nan), 16000)

    def test_infinite_audio_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.full(64000, np.inf), 16000)

    def test_empty_audio_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.array([]), 16000)

    def test_invalid_sample_rate_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.ones(64000), 0)

    def test_boolean_sample_rate_rejected(self):
        with self.assertRaises(ValueError):
            prepare(np.ones(64000), True)


if __name__ == "__main__":
    unittest.main()
