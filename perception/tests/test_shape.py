"""Camera-free tests of the body measurement (bodyshape.py)."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import synthbody
from bodyshape import BodyShape


class Shape(unittest.TestCase):
    """bodyshape on rendered depth images of synthetic people."""

    @staticmethod
    def stand(shape, build, t, seconds, frames=4):
        body, out = synthbody.Body(build), None
        depths = [body.depth_image(noise=0.003, rng=np.random.default_rng(k)) for k in range(frames)]
        for i in range(int(seconds * 30)):
            img, px = depths[i % frames]
            uv, P, vis = np.zeros((33, 2)), np.zeros((33, 3)), np.ones(33)
            for j, (x, y) in body.JOINTS.items():
                uv[j], P[j] = px(x, y), (x, -(y - 0.28), 1.8)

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


if __name__ == "__main__":
    unittest.main()
