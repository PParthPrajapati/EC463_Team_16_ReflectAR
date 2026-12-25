"""Camera-free tests of the body measurement (bodyshape.py)."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import synthbody
from bodyshape import BodyShape


class Shape(unittest.TestCase):
    """bodyshape on rendered depth images of synthetic people."""

    @staticmethod
    def stand(shape, build, t, seconds, frames=4, crossed=False, lean=0.0):
        body, out = synthbody.Body(build), None
        nearer = {}
        if crossed:                                       # forearms across the chest, 0.2 m in front of the joints
            body.JOINTS.update({13: (-0.2, 0.2), 15: (0.1, 0.32), 14: (0.2, 0.2), 16: (-0.1, 0.32)})
            nearer = {j: 0.2 for j in (13, 14, 15, 16)}
        depths = [body.depth_image(noise=0.003, rng=np.random.default_rng(k)) for k in range(frames)]
        for img, px in depths if crossed else ():
            v, u = np.mgrid[:img.shape[0], :img.shape[1]]
            for a, b in ((13, 15), (14, 16)):
                p, q = px(*body.JOINTS[a]), px(*body.JOINTS[b])
                q = p + (q - p) * 1.4                     # and the hand
                k = np.clip(((u - p[0]) * (q - p)[0] + (v - p[1]) * (q - p)[1]) / ((q - p) @ (q - p)), 0, 1)
                img[np.hypot(u - p[0] - k * (q - p)[0], v - p[1] - k * (q - p)[1]) < 11] = 1.8 - 0.24
        for i in range(int(seconds * 30)):
            img, px = depths[i % frames]
            uv, P, vis = np.zeros((33, 2)), np.zeros((33, 3)), np.ones(33)
            for j, (x, y) in body.JOINTS.items():
                uv[j], P[j] = px(x, y), (x, -(y - 0.28), 1.8 - nearer.get(j, 0.0) - (lean if j < 23 else 0.0))

            def line(us, vs):
                x, y = np.round(us).astype(int), np.round(vs).astype(int)
                ok = (x >= 0) & (x < img.shape[1]) & (y >= 0) & (y < img.shape[0])
                z = np.zeros(len(x))
                z[ok] = img[y[ok], x[ok]]
                return z
            out = shape.update(t + i / 30, line, uv, P, vis, 425.0, 425.0)
        return t + seconds, np.array(out["gz"]), np.array(body.message()["gz"])

    def test_one_bad_first_reading_is_soon_outvoted(self):
        s = BodyShape()
        s._level = lambda *a: (0.17, 0.20 if s.dn[1] == 0 else 0.10)    # as on the D415 recording
        self.stand(s, "average", 0.0, 1.0)
        self.assertLess(abs(s.d[1] - 0.10), 0.005)

    def test_the_next_person_is_measured_afresh(self):
        s = BodyShape()
        t, _, _ = self.stand(s, "slender", 0.0, 10)
        _, got, want = self.stand(s, "heavy", t, 10)
        self.assertLess(np.abs(got - want)[got > 0].mean(), 0.01)

    def test_crossed_arms_at_the_start_are_not_the_body(self):
        s = BodyShape()
        t, _, _ = self.stand(s, "average", 0.0, 1.5, crossed=True)
        _, got, want = self.stand(s, "average", t, 5)
        self.assertLess(np.abs(got - want)[got > 0].max(), 0.02)
        self.assertLess(np.abs(s.a - synthbody.Body("average").message()["a"]).max(), 0.015)

    def test_one_wrong_level_does_not_stay_wrong(self):
        s = BodyShape()
        t, _, _ = self.stand(s, "average", 0.0, 1.5)
        s.a[5] *= 0.7
        s.ga[3] *= 0.7
        s.gz[8] += 0.06
        _, got, want = self.stand(s, "average", t, 8)
        self.assertLess(np.abs(got - want)[got > 0].max(), 0.02)
        self.assertLess(np.abs(s.a - synthbody.Body("average").message()["a"]).max(), 0.015)

    def test_a_measured_front_outlasts_a_few_odd_seconds(self):
        s = BodyShape()
        t, _, _ = self.stand(s, "average", 0.0, 12)
        front = np.array(s.message()["gz"])
        t, _, _ = self.stand(s, "heavy", t, 2)            # as arms crossed on the chest, or a bag held there
        self.assertLess(np.abs(np.array(s.message()["gz"]) - front).max(), 0.03)

    def test_a_front_bent_towards_the_camera_is_not_measured(self):
        s = BodyShape()
        t, _, _ = self.stand(s, "average", 0.0, 3)
        front = s.gz.copy()
        self.stand(s, "average", t, 3, lean=0.25)
        np.testing.assert_array_equal(s.gz, front)

    def test_shoulder_tops_of_hanging_arms_stand(self):
        s = BodyShape()
        s._hangs = lambda *a: False                       # arms up
        t, _, _ = self.stand(s, "average", 0.0, 2)
        self.assertGreater(s.shn.min(), 12)               # better than none
        self.assertFalse(s.sh_good)
        del s._hangs
        t, _, _ = self.stand(s, "average", t, 3)
        self.assertTrue(s.sh_good)
        self.assertGreater(min(s.message()["sh"]), 0)
        tops = s.sh.copy()
        s._hangs = lambda *a: False
        self.stand(s, "average", t, 3)
        np.testing.assert_array_equal(s.sh, tops)


if __name__ == "__main__":
    unittest.main()
