"""The torso's depth off its whole front (torso.py)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geometry import Intrinsics
from torso import JOINTS, TorsoDepth, turned

K = Intrinsics(fx=690.0, fy=690.0, cx=480.0, cy=270.0, w=960, h=540)


def body(dist=1.8, yaw=0.0):
    """Joints' pixels of someone square to the camera or turned by `yaw`, arms out of the way."""
    P = np.zeros((33, 3))
    P[[11, 12, 23, 24]] = (0.18, -0.35, 0), (-0.18, -0.35, 0), (0.12, 0.15, 0), (-0.12, 0.15, 0)
    P[[13, 15, 17, 19]] = (0.45, -0.3, 0), (0.7, -0.3, 0), (0.8, -0.28, 0), (0.8, -0.32, 0)
    P[[14, 16, 18, 20]] = P[[13, 15, 17, 19]] * (-1, 1, 1)
    c, s = np.cos(yaw), np.sin(yaw)
    P = np.stack([c * P[:, 0], P[:, 1], dist + s * P[:, 0]], axis=1)
    return np.stack([K.cx + K.fx * P[:, 0] / P[:, 2], K.cy + K.fy * P[:, 1] / P[:, 2]], axis=1), P[:, 2]


class Front:
    """The depth image of a flat front, with whatever is laid before it."""
    def __init__(self, dist=1.8, yaw=0.0, noise=0.0, seed=0):
        self.d, self.y, self.n, self.r = dist, yaw, noise, np.random.default_rng(seed)
        self.over = []                           # (u, v, radius px, depth)

    def __call__(self, us, vs):
        x = (np.asarray(us) - K.cx) / K.fx
        z = self.d / (1.0 - x * np.tan(self.y)) + self.r.normal(0, self.n, len(x)) if self.n else self.d / (1.0 - x * np.tan(self.y))
        for u, v, r, d in self.over:
            z = np.where(np.hypot(us - u, vs - v) < r, d, z)
        return z


class TorsoTests(unittest.TestCase):
    def run_one(self, T, t, uv, f, own=None, dist=None):
        q = uv[list(JOINTS)]
        return T(t, uv, np.ones(33), dist or f.d, f, K, own if own is not None else [float(z) for z in f(q[:, 0], q[:, 1])])

    def test_a_turned_body(self):
        for yaw in (0.0, 0.5, -0.9):
            uv, z = body(yaw=yaw)
            got = self.run_one(TorsoDepth(), 0.0, uv, Front(yaw=yaw))
            np.testing.assert_allclose(got, z[list(JOINTS)], atol=0.012)

    def test_a_hand_before_a_hip_does_not_move_it(self):
        T, (uv, z), f = TorsoDepth(), body(), Front()
        for i in range(30):
            before = self.run_one(T, i / 30, uv, f)
        uv = uv.copy()
        uv[[13, 15, 17, 19]] = uv[23] + [(90, -60), (25, -10), (-10, 0), (-10, 6)]
        f.over = [(*uv[23], 30, 1.62)]
        own = [1.8, 1.8, 1.62, 1.8]              # what the few pixels at the hip say
        for i in range(30, 60):
            got = self.run_one(T, i / 30, uv, f, own)
        np.testing.assert_allclose(got, before, atol=0.003)

    def test_noise_at_one_joint_does_not_shake_it(self):
        T, (uv, z), f, r = TorsoDepth(), body(), Front(noise=0.004), np.random.default_rng(1)
        got = np.array([self.run_one(T, i / 30, uv, f, list(1.8 + r.normal(0, 0.012, 4))) for i in range(150)])[60:]
        self.assertLess(np.abs(np.diff(got, axis=0)).max(), 0.012)
        self.assertLess(np.abs(np.diff(got, axis=0)).mean(), 0.0025)

    def test_a_joints_own_surface_is_learnt(self):
        T, (uv, z), f = TorsoDepth(), body(), Front()
        for i in range(60):
            got = self.run_one(T, i / 30, uv, f, [1.83, 1.83, 1.77, 1.77])
        np.testing.assert_allclose(got, [1.83, 1.83, 1.77, 1.77], atol=0.004)

    def test_hidden_front_goes_with_the_body(self):
        T, (uv, z), f = TorsoDepth(), body(), Front()
        self.run_one(T, 0.0, uv, f)
        gone = lambda us, vs: np.zeros(len(us))
        got = T(0.03, uv, np.ones(33), 1.75, gone, K, [None] * 4)
        np.testing.assert_allclose(got, 1.75, atol=0.004)
        T.reset()
        self.assertIsNone(T(0.1, uv, np.ones(33), 1.75, gone, K, [None] * 4))


class TurnedTests(unittest.TestCase):
    """The far shoulder of somebody side-on goes behind the near one."""
    def pose(self, yaw):
        w = np.zeros((33, 3))
        for j, x in ((11, 0.18), (12, -0.18), (23, 0.12), (24, -0.12)):
            w[j] = x * np.cos(yaw), 0, x * np.sin(yaw)
        return w

    def test_facing_is_left_alone(self):
        Z = np.full(33, 1.8)
        np.testing.assert_array_equal(turned(Z, self.pose(0.2), np.ones(33, bool)), Z)

    def test_far_side_goes_behind(self):
        seen = np.ones(33, bool)
        seen[14] = False
        for yaw, near, far in ((np.pi / 2, 12, 11), (-np.pi / 2, 11, 12)):
            for noise in (-0.03, 0.03):                 # whichever of the two reads nearer
                Z = np.full(33, 1.8)
                Z[far] += noise
                out = turned(Z, self.pose(yaw), seen)
                self.assertAlmostEqual(out[near], 1.8)
                self.assertAlmostEqual(out[far], 1.8 + 0.36, places=6)
                self.assertEqual(out[15], 1.8)          # measured: where it was
                self.assertGreater(out[14], 1.9)        # hidden: back with the torso


if __name__ == "__main__":
    unittest.main()
