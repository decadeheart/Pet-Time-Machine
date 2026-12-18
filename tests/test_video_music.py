"""CPU-only checks for the local 144 bpm dance score."""
from importlib.util import find_spec
import unittest
import weakref

if find_spec("numpy") is None:
    raise unittest.SkipTest("The sample-only installation omits NumPy.")

import numpy as np

from cuda.video_music import BEAT, SAMPLE_RATE, soundtrack


class MusicTests(unittest.TestCase):
    def test_original_five_second_score(self):
        self.assertEqual(SAMPLE_RATE, 48_000)
        self.assertEqual(12 * BEAT, 5)
        pcm = soundtrack()
        np.testing.assert_array_equal(pcm, soundtrack(5))
        # Samples across the original melody, bass, brush and final resolve.
        np.testing.assert_allclose(
            pcm[[1000, 16000, 74582, 115322, 172112, 221620, 239920]],
            [.64594364, -.03382684, .08678881, .0912785, -.06124672, .00339115, -.00186609],
            atol=1e-5,
        )

    def test_all_endings_and_phrase_boundaries(self):
        for seconds in (*range(1, 11), 17, 30, 61):
            with self.subTest(seconds=seconds):
                pcm = soundtrack(seconds)
                self.assertEqual(pcm.shape, (seconds * SAMPLE_RATE,))
                self.assertEqual(pcm.dtype, np.float32)
                self.assertFalse(pcm.flags.writeable)
                self.assertTrue(np.isfinite(pcm).all())
                self.assertLessEqual(np.max(np.abs(pcm)), .81)
                self.assertGreater(np.max(np.abs(pcm[-4800:])), .01)
                self.assertEqual(pcm[0], 0)
                self.assertEqual(pcm[-1], 0)
                for index in range(5 * SAMPLE_RATE, len(pcm), 5 * SAMPLE_RATE):
                    self.assertEqual(pcm[index - 1], pcm[index])

    def test_variations_are_repeatable(self):
        pcm = soundtrack(20)
        np.testing.assert_array_equal(pcm, soundtrack(20))
        phrases = pcm.reshape(4, -1)
        for index, phrase in enumerate(phrases):
            for previous in phrases[:index]:
                self.assertGreater(np.mean(np.abs(phrase - previous)), .01)
        np.testing.assert_array_equal(phrases[-1], soundtrack())

    def test_maximum_duration_is_not_cached(self):
        pcm = soundtrack(300)
        self.assertEqual(pcm.shape, (14_400_000,))
        self.assertEqual(pcm.dtype, np.float32)
        for phrase in pcm.reshape(60, -1):
            self.assertTrue(np.isfinite(phrase).all())
            self.assertGreater(phrase.max(), .1)
        del phrase
        ref = weakref.ref(pcm)
        del pcm
        self.assertIsNone(ref())

    def test_invalid_durations(self):
        for seconds in (None, True, False, 0, -1, 301, "5", 3.2):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                soundtrack(seconds)
