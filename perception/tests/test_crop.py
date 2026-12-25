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

    def arms(self, drawn_in, wide=60.0):
        """Somebody 100 px from shoulders to hips, arms out, elbows and wrists this far in (px)."""
        uv = np.full((39, 2), 200.0)
        uv[[11, 12, 23, 24]] = [[200 + wide / 2, 150], [200 - wide / 2, 150], [200 + wide / 4, 250], [200 - wide / 4, 250]]
        uv[[13, 15]], uv[[14, 16]] = [290 - drawn_in, 150], [110 + drawn_in, 150]
        return {"uv": uv}

    def test_arms_are_checked_too(self):
        roi, elbow = (np.float32([200, 200]), 400.0, 0.0), lambda o: o["uv"][13, 0]
        for looks, wide, want in ((((1.0, 2.0), 60.0, 289.0)),               # drawn in for one picture: outvoted
                                  (((29.0, 31.0), 60.0, 260.0)),             # really drawn in
                                  (((1.0, 30.0), 60.0, 260.0)),              # the others disagree: it stands
                                  (((1.0, 2.0), 20.0, 260.0))):              # from the side: not questioned
            b = self.model([])
            b._landmarks = lambda rgb, c, side, rot, it=iter(looks): self.arms(next(it), wide)
            b._sure(None, roi, self.arms(0.0, wide))
            self.assertAlmostEqual(elbow(b._sure(None, roi, self.arms(30.0, wide))), want, delta=1.1)


if __name__ == "__main__":
    unittest.main()
