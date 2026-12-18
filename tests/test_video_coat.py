"""CPU-only tests of dance prompt selection on synthetic segmented faces."""
from importlib.util import find_spec
import unittest

if any(find_spec(name) is None for name in ("cv2", "numpy", "torch", "torchvision")):
    raise unittest.SkipTest("The sample-only installation omits the video dependencies.")

import cv2
import numpy as np

from cuda.video_coat import balance_blue, cat_variant, iris_reference, subject_mask


BLUE = (34, 64, 123)
AMBER = (168, 132, 58)


def face(eyes=(BLUE, BLUE), *, blaze=True):
    # A portrait after removing the side padding from the 360 x 360 model input.
    mask = np.zeros((360, 267), dtype=np.uint8)
    cv2.ellipse(mask, (130, 217), (109, 95), 0, 0, 360, 1, -1)
    cv2.ellipse(mask, (151, 137), (93, 76), 0, 0, 360, 1, -1)
    rgb = np.full((*mask.shape, 3), 92, dtype=np.uint8)
    white = (232, 232, 224)
    rgb[mask != 0] = white
    cv2.ellipse(rgb, (151, 137), (93, 76), 0, 0, 360, (187, 178, 168), -1)
    cv2.ellipse(rgb, (151, 146), (78, 38), 0, 0, 360, (148, 137, 127), -1)
    if blaze:
        cv2.fillConvexPoly(rgb, np.array([[151, 78], [123, 187], [179, 187]]), white)
    cv2.ellipse(rgb, (151, 184), (39, 20), 0, 0, 360, white, -1)
    cv2.ellipse(rgb, (151, 172), (6, 4), 0, 0, 360, (194, 108, 113), -1)
    for x, y, iris in ((120, 141, eyes[0]), (183, 144, eyes[1])):
        cv2.ellipse(rgb, (x, y), (12, 10), 0, 0, 360, iris, -1)
        cv2.ellipse(rgb, (x, y - 1), (5, 6), 0, 0, 360, (14, 12, 22), -1)
        cv2.circle(rgb, (x + 2, y - 4), 1, white, -1)
    return rgb, mask


class CatVariantTests(unittest.TestCase):
    def test_recover_connected_face_without_sampling_detached_background(self):
        rgb, mask = face()
        prob = mask.astype(np.float32) * .60
        prob[83:122, 95:178] = .95  # Only the forehead is certain.
        prob[320:350, 10:90] = .70  # Disconnected patch behind the cat.
        subject, variant = subject_mask(rgb, prob, "cat", True)
        self.assertEqual(variant, "blue-point")
        self.assertTrue(subject[241, 130])
        self.assertFalse(subject[340, 28])
        self.assertEqual(subject_mask(rgb, prob, "dog", True), (None, "dog"))
        self.assertEqual(subject_mask(rgb, prob, "cat", False), (None, "cat"))

    def test_weak_or_unconnected_evidence_does_not_change_pet(self):
        rgb, mask = face()
        prob = mask.astype(np.float32) * .60
        self.assertEqual(subject_mask(rgb, prob, "cat", True), (None, "cat"))
        prob[196:270, 52:209] = .92
        prob[178:192, :] = 0
        self.assertEqual(subject_mask(rgb, prob, "cat", True)[1], "cat")

    def test_iris_correction_only_reduces_excess_blue(self):
        sample = np.tile(np.uint8(BLUE), (24, 1, 1))
        target = cv2.cvtColor(sample, cv2.COLOR_RGB2LAB).reshape(-1, 3)
        self.assertIsNone(iris_reference(target[:10]))
        iris = iris_reference(target)
        self.assertIsNotNone(iris)
        frame = np.uint8([[(8, 129, 229), (15, 21, 32), (245, 245, 245),
                           (197, 114, 116), (132, 115, 100), AMBER]])
        source = frame.copy()
        balance_blue(frame, iris)
        self.assertLess(frame[0, 0, 2], source[0, 0, 2])
        self.assertGreater(frame[0, 0, 2], frame[0, 0, 1])
        np.testing.assert_array_equal(frame[0, 1:], source[0, 1:])

    def test_blue_eyes_near_bottom_of_partial_face_mask(self):
        rgb, mask = face()
        # Missing the muzzle and body can leave both irises below the old
        # 72% cut-off (y = 138), even with a clear white blaze and dark cheeks.
        partial = np.zeros_like(mask)
        partial[79:161, 63:197] = mask[79:161, 63:197]
        self.assertEqual(cv2.boundingRect(partial), (63, 79, 134, 82))
        self.assertEqual(cat_variant(rgb, partial), "blue-point")

    def test_deep_blue_eyes_and_white_blaze_survive_jpeg(self):
        rgb, mask = face()
        self.assertEqual(cat_variant(rgb, mask), "blue-point")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for quality in (91, 75):
            with self.subTest(quality=quality):
                ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
                self.assertTrue(ok)
                decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
                self.assertEqual(cat_variant(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), mask), "blue-point")

    def test_blue_eyes_without_white_blaze(self):
        self.assertEqual(cat_variant(*face(blaze=False)), "blue")

    def test_amber_eyes_with_white_blaze(self):
        self.assertEqual(cat_variant(*face((AMBER, AMBER))), "cat")

    def test_one_blue_eye_is_insufficient(self):
        for eyes in ((BLUE, AMBER), (AMBER, BLUE)):
            with self.subTest(eyes=eyes):
                self.assertEqual(cat_variant(*face(eyes)), "cat")

    def test_blue_background_is_outside_mask(self):
        rgb, mask = face((AMBER, AMBER))
        # Two eye-sized spots on a backdrop are plausible paired candidates.
        for x in (120, 183):
            cv2.ellipse(rgb, (x, 46), (12, 10), 0, 0, 360, BLUE, -1)
        self.assertEqual(cat_variant(rgb, mask), "cat")
        rgb[mask == 0] = BLUE
        self.assertEqual(cat_variant(rgb, mask), "cat")

    def test_blue_collar_inside_mask(self):
        rgb, mask = face((AMBER, AMBER))
        cv2.rectangle(rgb, (56, 217), (204, 228), BLUE, -1)
        self.assertEqual(cat_variant(rgb, mask), "cat")

    def test_two_blue_tags_low_on_white_chest(self):
        rgb, mask = face((AMBER, AMBER))
        for x in (100, 163):
            cv2.ellipse(rgb, (x, 257), (12, 10), 0, 0, 360, BLUE, -1)
        self.assertEqual(cat_variant(rgb, mask), "cat")
