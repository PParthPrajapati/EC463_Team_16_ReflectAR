"""Somebody too close for their head to be in the picture keeps their pose, and nobody else gets one (closeup.py)."""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from closeup import CloseUp

H, W = 540, 960


def result(dx=0.0):
    """A torso from (330, 200) to (630, 700), the head above the picture."""
    uv = np.full((33, 2), (480.0, 400.0))
    uv[0] = 480, -60
    uv[[11, 12]], uv[[13, 14]], uv[[23, 24]] = ((630, 200), (330, 200)), ((660, 480), (300, 480)), ((590, 700), (370, 700))
    vis = np.ones(33)
    vis[11] = 0.3
    seg = np.zeros((256, 256))
    seg[60:, 70:190] = 1.0                           # x 262..712 and y from 225 at 3.75 px, less 40: see M
    return {"uv": uv + [dx, 0], "vis": vis, "world": np.zeros((33, 3)), "seg": seg, "seg_affine": np.float32([[3.75, 0, dx], [0, 3.75, -40]])}


class Model:
    """The pose model, with these answers."""
    def __init__(self, first, look=None):
        self.first, self.answer, self.roi, self.last = [first], look, None, None

    def __call__(self, bgr):
        self.roi = (np.float32([480, 500]), 1500.0, 0.0)
        return self.first.pop() if self.first else None

    def look(self, rgb, *roi, edge=False):
        self.roi = roi
        return self.answer


class CloseUpTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.cloth = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), np.uint8), (0, 0), 3)
        self.cloth = cv2.normalize(self.cloth, None, 0, 255, cv2.NORM_MINMAX)
        self.room = np.roll(self.cloth[::-1], 91, axis=1)

    def picture(self, dx):
        """The body, dx px to the right of where it was, before the room; and the depth of it."""
        on = np.zeros((H, W), bool)
        on[180:, 262 + dx:712 + dx] = True
        img = np.where(on[..., None], np.roll(self.cloth, dx, axis=1), self.room)
        return img, np.where(on, 0.5, 3.0).astype(np.float32)

    def start(self, look=None):
        cu = CloseUp(Model(result(), look))
        out = cu(self.picture(0)[0], 0.0)
        self.assertTrue(cu.close)
        self.assertGreater(out["vis"][11], 0.5)      # (the shoulder outside the picture: without it there's no distance)
        return cu

    def test_carried_along_where_the_model_sees_nobody(self):
        cu = self.start()
        for n in range(1, 11):
            img, depth = self.picture(12 * n)
            out = cu(img, n / 30, depth)
        self.assertIn("grown", out)
        np.testing.assert_allclose(out["uv"][12], [330 + 120, 200], atol=6)

    def test_put_where_the_outline_is_seen(self):
        # the flow is 36 px behind (an arm turning: its outline slides over the cloth) and 5 % too large
        cu, (img, depth) = self.start(), self.picture(60)
        M = cu._outline(img, depth, np.float64([[1.05, 0, 24 - 0.05 * 487], [0, 1.05, -0.05 * 380]]))
        x = (M @ np.array([[262, 712], [400, 400], [1, 1]]))[0]
        np.testing.assert_allclose(x, [322, 772], atol=12)

    def test_no_garment_nearer_than_can_be_drawn(self):
        cu = self.start()
        cu.rim, cu.line, cu.way = np.array([100.0, 270.0]), np.array([[100.0, 270.0]]), np.array([-1.0, 0.0])
        cu.out = {**cu.out, "uv": 3.0 * cu.out["uv"], "grown": 3.0}
        cu.grown = 3.0
        out = cu._drawable((H, W, 3))
        self.assertAlmostEqual(np.linalg.norm(out["uv"][11] - out["uv"][12]), 0.7 * W, delta=1)
        self.assertAlmostEqual(out["grown"], 3.0 * 0.7 * W / 900, delta=0.01)
        self.assertIn("edge", out)

    def test_the_model_is_believed_where_the_body_went_and_not_elsewhere(self):
        img, depth = self.picture(12)
        self.assertNotIn("grown", self.start(result(14.0))(img, 0.03, depth))
        self.assertIn("grown", self.start(result(-200.0))(img, 0.03, depth))

    def test_nobody_there_any_more(self):
        self.assertIsNone(self.start()(self.room, 0.03, np.full((H, W), 3.0, np.float32)))

    def test_not_carried_for_ever(self):
        cu, last = self.start(), 0.0
        for n in range(1, 150):
            if cu(*self.picture(0)[:1], n / 30, self.picture(0)[1]) is not None:
                last = n / 30
        self.assertLess(last, 3.2)
        self.assertGreater(last, 2.5)


if __name__ == "__main__":
    unittest.main()
