"""arms.py: bones keep their length when a joint's depth is that of something in front of it."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arms import ArmLengths  # noqa: E402

VIS = np.ones(33)


def body(E, W):
    P = np.zeros((33, 3))
    P[:, 2] = 1.9
    P[11], P[13], P[15] = (0.2, -0.3, 1.9), E, W
    P[12], P[14], P[16] = (-0.2, -0.3, 1.9), (-0.25, 0.0, 1.9), (-0.25, 0.26, 1.9)
    for k in (17, 19, 21):
        P[k] = P[15] + (0.0, 0.08, 0.0)
    return P


def lengths(P):
    return np.linalg.norm(P[13] - P[11]), np.linalg.norm(P[15] - P[13])


class Arms(unittest.TestCase):
    def setUp(self):
        self.a = ArmLengths()
        self.side = body((0.25, 0.0, 1.9), (0.25, 0.26, 1.9))
        for i in range(30):
            self.a(i / 30, self.side, VIS)

    def test_leaves_a_good_arm_alone(self):
        out = self.a(1.0, self.side, VIS)
        np.testing.assert_array_equal(out, self.side)

    def test_elbow_hidden_behind_the_hand(self):
        # the arm held at the camera: the elbow's depth is the hand's
        true = body((0.22, -0.28, 1.61), (0.23, -0.25, 1.36))
        seen = true.copy()
        seen[13] *= 1.37 / seen[13, 2]
        out = self.a(1.0, seen, VIS)
        up, fore = lengths(out)
        self.assertLess(abs(up - 0.304) / 0.304, 0.09)
        self.assertLess(abs(fore - 0.26) / 0.26, 0.09)
        self.assertLess(np.linalg.norm(out[13] - true[13]), 0.05)
        self.assertLess(np.linalg.norm(out[15] - true[15]), 0.05)

    def test_usual_proportions_until_the_arms_are_measured(self):
        P = body((0.22, -0.28, 1.37), (0.23, -0.25, 1.36))
        P[[11, 12], 2] = 1.9
        P[23], P[24] = (0.1, 0.2, 1.9), (-0.1, 0.2, 1.9)
        up, fore = lengths(ArmLengths()(0.0, P, VIS))
        self.assertLess(up, 0.36)
        self.assertGreater(fore, 0.2)

    def test_does_nothing_without_a_body_to_go_by(self):
        P = body((0.22, -0.28, 1.37), (0.23, -0.25, 1.36))
        P[[23, 24]] = P[[11, 12]]
        self.assertIs(ArmLengths()(0.0, P, VIS), P)


if __name__ == "__main__":
    unittest.main()
