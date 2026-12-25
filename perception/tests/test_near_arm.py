"""An arm held out at the camera: the person is not lost for it."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blazepose import FOUND, KEEP_FRAMES, KEPT, BlazePose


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
