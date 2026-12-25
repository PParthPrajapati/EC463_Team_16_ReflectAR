"""Following the hands with the hand model (handpose.HandTracker, HandFix)."""
import os
import sys
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handpose import SAME, HandFix, HandTracker

HAND = np.zeros((21, 2))
for f in range(5):                                   # five fingers fanned out, 60 px long, pointing up
    for k in range(4):
        HAND[1 + 4 * f + k] = (-20 + 10 * f, -(30 + 10 * k) if f else -(12 + 9 * k))


def pose(left=(300.0, 200.0), right=(150.0, 200.0)):
    uv = np.zeros((33, 2))
    for w, e, p, i, at in ((15, 13, 17, 19, left), (16, 14, 18, 20, right)):
        uv[w] = at
        uv[e], uv[p], uv[i] = uv[w] + (0, 80), uv[w] + (12, -34), uv[w] + (-12, -34)
    return uv


class Model:
    """Finds the hand (of those at `at`) nearest to the middle of the region it is given."""
    def __init__(self, at):
        self.at, self.calls = at, 0

    def __call__(self, rgb, roi):
        self.calls += 1
        c = np.asarray(roi[0])
        d = [np.hypot(*(np.add(a, (0, -30)) - c)) for a in self.at]
        k = int(np.argmin(d)) if d else -1
        ok = k >= 0 and d[k] < 0.5 * roi[1]
        return {"score": 0.95 if ok else 0.1, "uv": HAND + self.at[k] if ok else HAND}


class HandTests(unittest.TestCase):
    def test_both_are_found_and_then_followed(self):
        m = Model([(300, 200), (150, 200)])
        T = HandTracker(m)
        got = T(None, pose(), ["left", "right"])
        self.assertEqual(sorted(got), ["left", "right"])
        np.testing.assert_allclose(got["left"][0], (300, 200))
        m.calls = 0
        T(None, pose(), ["left", "right"])
        self.assertEqual(m.calls, 2)                 # one look each, where they were

    def test_one_hand_is_not_taken_for_both(self):
        got = HandTracker(Model([(300, 200)]))(None, pose(right=(285.0, 200.0)), ["left", "right"])
        self.assertEqual(list(got), ["left"])

    def test_a_hand_far_from_the_wrist_is_another(self):
        self.assertEqual(HandTracker(Model([(300, 120)]))(None, pose(), ["left"]), {})

    def test_a_late_look_holds_nothing_up(self):
        m = Model([(300, 200)])
        T = HandTracker(m, wait_s=0.02)
        T.pool.submit(int).result()                  # (its thread is up)
        T.wait_s = None
        T(None, pose(), ["left"])
        T.wait_s, go = 0.02, threading.Event()
        T.hands = lambda *a: (go.wait(), m(*a))[1]
        moved = pose(left=(310.0, 204.0))
        for _ in range(3):
            t = time.perf_counter()
            np.testing.assert_allclose(T(None, moved, ["left"])["left"][0], (310, 204))
            self.assertLess(time.perf_counter() - t, 0.2)
        go.set()
        T.wait_s, m.at = None, [(320, 210)]
        T(None, moved, ["left"])                     # the late one
        np.testing.assert_allclose(T(None, pose(left=(318.0, 208.0)), ["left"])["left"][0], (320, 210))

    def test_joints_move_over_and_back_smoothly(self):
        F, uv = HandFix(), pose()
        found = {"left": HAND + (310, 205)}
        w = np.array([F(i / 30, uv, found if 5 <= i < 40 else {})[15] for i in range(80)])
        np.testing.assert_allclose(w[4], (300, 200))
        np.testing.assert_allclose(w[39], (310, 205), atol=0.2)
        np.testing.assert_allclose(w[79], (300, 200), atol=0.2)
        self.assertLess(np.hypot(*np.diff(w, axis=0).T).max(), 3.0)
        np.testing.assert_allclose(F(3.0, uv, {})[[a for a, _ in SAME["right"]]], uv[[a for a, _ in SAME["right"]]])


if __name__ == "__main__":
    unittest.main()
