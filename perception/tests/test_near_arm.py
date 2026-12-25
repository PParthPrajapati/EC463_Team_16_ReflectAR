"""An arm held out at the camera: its depth is taken, and the person is not lost for it."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blazepose import FOUND, KEEP_FRAMES, KEPT, BlazePose
from realsense import SensorDepth


class Cam:
    depth_scale = 0.001

    def __init__(self, mm):
        self.depth = np.full((48, 64), mm, np.uint16)


class HeldOut(unittest.TestCase):
    def test_a_hand_may_be_much_nearer_than_guessed_but_not_farther(self):
        s = SensorDepth.__new__(SensorDepth)
        s.cam = Cam(850)
        self.assertIsNone(s.joint(320, 240, 640, 480, 1.4))
        self.assertAlmostEqual(s.joint(320, 240, 640, 480, 1.4, near=0.65), 0.85, places=3)
        self.assertIsNone(s.joint(320, 240, 640, 480, 0.4, near=0.65))
        self.assertIsNone(s.joint(320, 240, 640, 480, 1.6, near=0.65))


class Kept(unittest.TestCase):
    def pose(self):
        """A tracker whose model answers with whatever score it is given."""
        bp = BlazePose.__new__(BlazePose)
        bp.weak, bp.roi = KEEP_FRAMES, None
        raw = np.zeros((39, 5), np.float32)
        raw[:, :2] = 128 + 40 * np.random.default_rng(1).standard_normal((39, 2))
        bp.lm = lambda x: [raw.reshape(1, -1), np.float32([[self.score]]), np.zeros((1, 256, 256, 1), np.float32),
                           np.zeros((1, 64, 64, 39), np.float32), np.zeros((1, 117), np.float32)]
        return bp

    def seen(self, bp, score):
        self.score = score
        return bp._landmarks(np.zeros((256, 256, 3), np.uint8), np.array([128.0, 128.0]), 256.0, 0.0) is not None

    def test_a_weak_score_keeps_a_person_but_does_not_find_one(self):
        weak = (FOUND + KEPT) / 2
        bp = self.pose()
        self.assertFalse(self.seen(bp, weak))
        self.assertTrue(self.seen(bp, 0.9))
        self.assertTrue(self.seen(bp, weak))
        self.assertFalse(self.seen(bp, KEPT / 2))

    def test_a_person_is_not_kept_for_ever(self):
        bp = self.pose()
        self.seen(bp, 0.9)
        kept = [self.seen(bp, KEPT + 0.05) for _ in range(KEEP_FRAMES + 5)]
        self.assertEqual(kept, [True] * KEEP_FRAMES + [False] * 5)


if __name__ == "__main__":
    unittest.main()
