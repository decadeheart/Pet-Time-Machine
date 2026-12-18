"""Duration and encoding regressions. Never load model weights or contact a service."""
from importlib.util import find_spec
from io import BytesIO
import unittest

from cuda.video_timeline import FPS, frame_count, timeline


class TimelineTests(unittest.TestCase):
    def test_every_supported_length(self):
        for seconds in range(1, 301):
            with self.subTest(seconds=seconds):
                shots = list(timeline(seconds))
                index = 0
                for i, shot in enumerate(shots):
                    self.assertEqual(shot.start, index)
                    self.assertGreaterEqual(shot.length, 30)
                    self.assertLessEqual(shot.length + int(shot.follow), 97)
                    if shot.follow:
                        self.assertTrue(i and not shots[i - 1].follow and not shot.close)
                    if shot.close:
                        self.assertEqual(i, len(shots) - 1)
                        self.assertLessEqual(shot.length + 8, 65)
                    index += shot.length
                self.assertEqual(index, seconds * FPS)
                self.assertEqual(shots[-1].close, seconds >= 4)
        self.assertEqual([s.length for s in timeline(5)], [97, 53])

    def test_invalid_duration(self):
        for bad in (0, 301, -1, True, 3.0, "10", None):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                frame_count(bad)


@unittest.skipUnless(all(find_spec(x) for x in ("av", "numpy", "cv2")), "Full video dependencies needed")
class EncodeTests(unittest.TestCase):
    @staticmethod
    def shot(shot):
        import numpy as np
        pixels = np.full((96, 72, 3), 255, dtype=np.uint8)
        pixels[24:60, 20:54] = (120, 80 + shot.start % 100, 30)
        return np.broadcast_to(pixels, (shot.length, *pixels.shape))

    def test_pcm_video_and_progress_share_exact_clock(self):
        import av
        from cuda.video_export import encode_clip
        for seconds in (1, 7):
            with self.subTest(seconds=seconds):
                progress = []
                data = encode_clip(seconds, self.shot, lambda: None, progress.append)
                self.assertEqual(progress, sorted(set(progress)))
                self.assertEqual(progress[-1], seconds * FPS)
                with av.open(BytesIO(data)) as clip:
                    self.assertIn("AIGC", clip.metadata)
                    self.assertEqual(clip.duration, seconds * 1_000_000)
                    self.assertEqual(clip.streams.video[0].frames, seconds * FPS)
                    self.assertEqual(clip.streams.video[0].average_rate, FPS)
                    audio = clip.streams.audio[0]
                    self.assertEqual(audio.duration * audio.time_base, seconds)
                    self.assertEqual(sum(1 for _ in clip.decode(video=0)), seconds * FPS)

    def test_cancellation_prevents_future_shots(self):
        from cuda.video_export import encode_clip
        calls = []

        def shot(spec):
            calls.append(spec)
            return self.shot(spec)

        def check():
            if calls:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            encode_clip(300, shot, check)
        self.assertEqual(len(calls), 1)
