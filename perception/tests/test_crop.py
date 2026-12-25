"""The pose model's crop holds still, and a single picture's wild answer is not believed (blazepose.py)."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blazepose import BlazePose, KEEP_FRAMES, follow


class FollowTests(unittest.TestCase):
    ROI = (np.float32([480, 270]), 400.0, 0.1)

    def test_jitter_does_not_move_it(self):
        c, s, r = follow(self.ROI, (np.float32([488, 266]), 404.0, 0.11))
        np.testing.assert_allclose(c, self.ROI[0], atol=1e-4)
        self.assertAlmostEqual(s, 400.0, places=3)
        self.assertAlmostEqual(r, 0.1, places=5)

    def test_follows_to_within_the_slack(self):
        c, _, _ = follow(self.ROI, (np.float32([680, 270]), 400.0, 0.1))
        self.assertAlmostEqual(float(680 - c[0]), 0.05 * 400, places=2)

    def test_turns_the_short_way(self):
        _, _, r = follow((self.ROI[0], 400.0, math.pi - 0.2), (self.ROI[0], 400.0, -math.pi + 0.2))
        self.assertGreater(r, math.pi - 0.2)


class SureTests(unittest.TestCase):
    def model(self, others):
        """A BlazePose whose next looks at the picture give the torso at these offsets (px)."""
        b = BlazePose.__new__(BlazePose)
        b.roi, b.weak, b.last, looks = "first", KEEP_FRAMES, None, iter(others)
        def look(rgb, c, side, rot):
            b.roi = "again"
            return self.at(next(looks))
        b._landmarks = look
        return b

    def at(self, x):
        return {"uv": np.full((39, 2), 200.0) + x}

    def test_wild_answer_is_outvoted(self):
        roi, b = (np.float32([200, 200]), 400.0, 0.0), self.model([1.0, 2.0])
        b._sure(None, roi, self.at(0.0))
        out = b._sure(None, roi, self.at(90.0))
        self.assertLess(out["uv"].max(), 210)
        self.assertEqual(b.roi, "again")

    def test_real_jump_is_kept_and_small_ones_not_questioned(self):
        roi, b = (np.float32([200, 200]), 400.0, 0.0), self.model([89.0, 91.0])
        b._sure(None, roi, self.at(0.0))
        self.assertEqual(b._sure(None, roi, self.at(5.0))["uv"][0, 0], 205.0)      # (no look taken)
        self.assertEqual(b._sure(None, roi, self.at(90.0))["uv"][0, 0], 290.0)


if __name__ == "__main__":
    unittest.main()
