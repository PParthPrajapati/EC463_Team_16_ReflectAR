"""arms.py: bones keep their length when a joint's depth is that of something in front of it."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arms import ARM_R, ArmLengths, ArmsOutside, beside_edge  # noqa: E402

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


class Lens:
    fx = fy = 700.0
    cx, cy = 480.0, 270.0


def seen(P):
    return P[:, :2] / P[:, 2:] * 700.0 + (480.0, 270.0)


class CloseToTheLens(unittest.TestCase):
    def setUp(self):
        self.P = body((0.25, 0.0, 1.85), (0.25, 0.26, 1.8))

    def test_an_arm_out_of_the_picture_keeps_its_shape(self):
        a, size = ArmsOutside(), (960, 540)
        a(self.P, seen(self.P), Lens, size, False)
        near = self.P - [0.0, 0.0, 1.4]              # half a metre off: the elbow is below the picture
        near[:, 1] += 0.25
        guess = near.copy()
        guess[13] = near[11] + (0.02, 0.12, -0.27)   # the guess: pointed at the camera
        guess[15] = guess[13] + (0.0, 0.2, 0.1)
        uv = seen(near)
        self.assertGreater(uv[13, 1], 540)
        uv[13] = uv[11] + 0.6 * (uv[13] - uv[11])    # seen along the right line, too short
        uv[13, 1] = max(uv[13, 1], 541)
        out = a(guess, uv, Lens, size, True)
        self.assertAlmostEqual(lengths(out)[0], lengths(self.P)[0], delta=0.005)
        self.assertAlmostEqual(out[13, 2] - out[11, 2], -0.05, delta=0.005)
        np.testing.assert_allclose(out[15] - out[13], self.P[15] - self.P[13], atol=1e-6)
        np.testing.assert_array_equal(a(guess, uv, Lens, size, False), guess)      # further off the model is right

    def test_an_elbow_out_of_the_picture_stays_out_of_the_lens(self):
        # last seen well in front of the shoulder; right at the camera that would be 12 cm from the lens
        a, size = ArmsOutside(), (960, 540)
        P = body((0.24, -0.08, 1.7), (0.24, 0.1, 1.75))
        a(P, seen(P), Lens, size, False)
        near = P - [0.0, 0.0, 1.58]
        near[:, 1] += 0.3
        uv = seen(near)
        self.assertGreater(uv[13, 1], 540)
        out = a(near, uv, Lens, size, True)
        self.assertLess(near[13, 2], 0.15)
        self.assertGreaterEqual(out[13, 2], 0.299)
        self.assertAlmostEqual(lengths(out)[0], lengths(P)[0], delta=0.005)

    def test_the_arm_is_laid_along_the_edge_seen(self):
        P = self.P - [0.0, 0.0, 1.4]
        at = seen(P)[[11, 13]].mean(axis=0)
        for off in (0.0, 0.15):                      # metres from the arm's middle to the edge
            edge = at + [off * 700 / P[[11, 13], 2].mean(), 0.0], np.array([1.0, 0.0])
            out = beside_edge(P, Lens, edge, 0.01)
            left = off - (out - P)[11, 0]
            self.assertAlmostEqual(left, ARM_R, delta=0.03)
            np.testing.assert_allclose(out - P, np.tile((out - P)[0], (33, 1)), atol=1e-9)

    def test_the_users_own_hem_does_not_stick_out_beside_the_sleeve(self):
        # the edge stands off the arm more and more, down to the hem of the shirt they came in
        P = self.P - [0.0, 0.0, 1.4]
        a, b = seen(P)[[11, 13]]
        off = np.linspace(0.07, 0.11, 21)            # metres from the arm's middle to the edge
        z = P[11, 2] + np.linspace(0, 1, 21) * (P[13, 2] - P[11, 2])
        line = a + np.linspace(0, 1, 21)[:, None] * (b - a) + np.stack([off * 700 / z, 0 * z], axis=1)
        out = beside_edge(P, Lens, (line, np.array([1.0, 0.0])), 0.02)
        left = off - (out - P)[11, 0]
        self.assertGreater((left < ARM_R + 0.01).mean(), 0.75)
        self.assertGreater(left.min(), 0.02)         # and no further out than that takes


class Arms(unittest.TestCase):
    def setUp(self):
        self.a = ArmLengths()
        self.side = body((0.25, 0.0, 1.9), (0.25, 0.26, 1.9))
        for i in range(30):
            self.a(i / 30, self.side, VIS)

    def test_leaves_a_good_arm_alone(self):
        out = self.a(1.0, self.side, VIS)
        np.testing.assert_array_equal(out, self.side)

    def test_the_elbow_stays_on_the_side_the_pose_model_gives(self):
        # leaning in, a hand on the thigh: the arm seen end on, as long with its elbow nearer as with it farther
        a, rng = ArmLengths(), np.random.default_rng(0)
        a.len = np.array([0.29, 0.27])
        world = np.zeros((33, 3))
        for side in (0.17, -0.17):
            world[13, 2] = side
            z = []
            for i in range(60):
                P = body((0.41, 0.25, 1.03), (0.40, 0.45, 1.15))
                P[11] = 0.42, 0.11, 1.06
                P[[13, 15]] *= 1 + rng.normal(0, 0.01, (2, 1))
                out = a(i / 30, P, np.zeros(33), world)
                z.append(out[13, 2] - out[11, 2])
                up, fore = lengths(out)
                self.assertTrue(0.26 < up < 0.32 and 0.24 < fore < 0.30, (up, fore))
            self.assertGreater(min(np.array(z) * np.sign(side)), 0.1)
            self.assertLess(np.std(z), 0.04)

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
