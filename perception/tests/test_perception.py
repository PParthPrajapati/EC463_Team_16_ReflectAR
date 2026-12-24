"""Camera-free tests of the tracking maths, gestures, distance estimate and the TCP link.

    cd perception && .venv/bin/python -m unittest discover tests
"""
import json, math, os, socket, struct, sys, time, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import distance
from distance import DistanceEstimator, RangeCheck
from fake_server import skeleton
from filters import KalmanCV, OneEuro, PosePredictor, RayPredictor
from geometry import CameraToMirror, Intrinsics, skeleton_distance
from gestures import Gestures
from transport import Streamer

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "..", "calib", "config.json")))
DEPTH_CFG = {"fusion_weight": 0.7, "torso_surface_offset_m": 0.1}
IDENTITY = {"skel": (1.0, 0.0), "da": (1.0, 0.0), "points": [], "calibrated": True}


class Geometry(unittest.TestCase):
    def test_camera_axes_flip_into_the_mirror_frame(self):
        m = CameraToMirror({"pos_m": [0.1, 0.6, 0.0]})
        np.testing.assert_allclose(m([0.2, 0.3, 2.0]), [-0.1, 0.3, 2.0])

    def test_tilted_camera_sees_a_point_ahead_as_lower(self):
        m = CameraToMirror({"pos_m": [0, 0, 0], "tilt_down_deg": 10})
        x, y, z = m([0, 0, 2.0])
        self.assertAlmostEqual(y, -2 * math.sin(math.radians(10)))
        self.assertAlmostEqual(z, 2 * math.cos(math.radians(10)))

    def test_intrinsics_from_field_of_view(self):
        K = Intrinsics.load({"hfov_deg": 90.0}, 1280, 720)
        self.assertAlmostEqual(K.fx, 640)
        self.assertEqual((K.cx, K.cy), (640, 360))

    def test_skeleton_distance_recovers_the_true_distance(self):
        K = Intrinsics(900, 900, 640, 360, 1280, 720)
        world = np.zeros((33, 3))
        world[11], world[12], world[23], world[24] = (0.18, -0.5, 0), (-0.18, -0.5, 0), (0.1, 0, 0), (-0.1, 0, 0)
        uv = np.stack([K.fx * world[:, 0] / 2.2 + K.cx, K.fy * world[:, 1] / 2.2 + K.cy], axis=1)
        self.assertAlmostEqual(skeleton_distance(uv, world, np.ones(33), K), 2.2)
        self.assertIsNone(skeleton_distance(uv, world, np.zeros(33), K))


class Filters(unittest.TestCase):
    def test_constant_input_passes_through(self):
        f = OneEuro()
        for i in range(10):
            out = f(np.array([1.5]), i / 30)
        self.assertAlmostEqual(float(out[0]), 1.5)

    def test_kalman_learns_velocity(self):
        f = KalmanCV()
        for i in range(60):
            p, v = f(np.array([0.8 * i / 30]), i / 30)
        self.assertAlmostEqual(float(v[0]), 0.8, places=2)

    def test_kalman_restarts_after_an_impossible_jump(self):
        f = KalmanCV()
        for i in range(10):
            f(np.array([0.0]), i / 30)
        p, v = f(np.array([2.0]), 10 / 30)
        self.assertEqual((float(p[0]), float(v[0])), (2.0, 0.0))

    def test_deadband_keeps_noise_at_rest_from_opening_the_filter(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.002, 600)
        def steps(**kw):
            f = OneEuro(0.1, 5.0, **kw)
            y = np.array([f(np.array([v]), i / 30)[0] for i, v in enumerate(x)])
            return np.abs(np.diff(y[60:])).mean()
        self.assertLess(steps(deadband=0.03), 0.8 * steps())
        f = OneEuro(0.1, 5.0, deadband=0.03)                  # and a real movement still gets through
        for i in range(60):
            y = f(np.array([0.3 * i / 30]), i / 30)
        self.assertLess(0.3 * 59 / 30 - y[0], 0.05)

    def test_predictor_is_still_at_rest_and_tracks_motion(self):
        f, rng = PosePredictor(), np.random.default_rng(0)
        for i in range(90):
            _, v = f(rng.normal(0, 0.001, (1, 3)), i / 30)
        self.assertLess(np.abs(v).max(), 0.01)
        f.reset()
        for i in range(60):
            _, v = f(np.array([[1.0 * i / 30, 0.0, 2.0]]), i / 30)
        self.assertAlmostEqual(float(v[0, 0]), 1.0, places=1)

    def test_depth_noise_on_a_low_joint_is_not_motion(self):
        """A hip 300 px below the image centre whose measured depth jitters, on someone standing still."""
        f, rng = RayPredictor(), np.random.default_rng(0)
        out = []
        for i in range(300):
            z = 1.7 + rng.normal(0, 0.02)
            px = rng.normal(0, 1.0, 2) + (120, 300)
            p, v = f(np.array([[px[0] * z / 700, px[1] * z / 700, z]]), i / 30)
            out.append(np.r_[p[0], v[0]])
        out = np.array(out[60:])
        self.assertLess(np.abs(out[:, 3:]).max(), 0.05)
        self.assertLess(np.diff(out[:, 1]).std(), 0.003)

    def test_ray_predictor_recovers_a_velocity(self):
        f, v = RayPredictor(), np.array([0.6, -0.2, -0.9])
        for i in range(60):
            p, got = f(np.array([[0.2, 0.4, 3.0]]) + v * i / 30, i / 30)
        np.testing.assert_allclose(got[0], v, atol=0.08)


class Distance(unittest.TestCase):
    def test_range_check_has_hysteresis(self):
        r = RangeCheck(1.0, 3.0, 0.05)
        self.assertEqual([r(d) for d in (0.97, 0.94, 1.03, 1.06, 3.04, 3.06, 2.97, 2.94, None)],
                         ["ok", "too_close", "too_close", "ok", "ok", "too_far", "too_far", "ok", "none"])

    def test_cues_that_agree_are_blended(self):
        e = DistanceEstimator(IDENTITY, DEPTH_CFG, sensor=False)
        self.assertAlmostEqual(e(2.0, [2.1], 0.0), 0.7 * 2.2 + 0.3 * 2.0)

    def test_cues_that_disagree_trust_depth(self):
        e = DistanceEstimator(IDENTITY, DEPTH_CFG, sensor=False)
        self.assertAlmostEqual(e(4.0, [1.9], 0.0), 2.0)

    def test_measured_depth_is_used_alone(self):
        e = DistanceEstimator(IDENTITY, DEPTH_CFG, sensor=True)
        self.assertAlmostEqual(e(2.4, [1.9], 0.0), 2.0)

    def test_depth_is_held_through_a_brief_dropout_only(self):
        e = DistanceEstimator(IDENTITY, DEPTH_CFG, sensor=True)
        e(3.0, [1.9], 0.0)
        e(3.0, [], 0.4)
        self.assertEqual(e.z_da, 2.0)
        e(3.0, [], 0.6)
        self.assertIsNone(e.z_da)

    def test_calibration_fit(self):
        one = [{"d": 2.0, "skel": 1.0}]
        two = [{"d": 1.0, "skel": 1.0}, {"d": 3.0, "skel": 2.0}]
        self.assertEqual(distance._fit(one, "skel"), (2.0, 0.0))
        np.testing.assert_allclose(distance._fit(two, "skel"), (2.0, -1.0))


class GestureEvents(unittest.TestCase):
    K = Intrinsics(900, 900, 640, 360, 1280, 720)

    def swipes(self, seconds, direction):
        g = Gestures({**CFG["gestures"], "swipe_direction": direction})
        events = []
        for i in range(int(seconds * 30)):
            J = skeleton(i / 30, "swipe")
            uv = np.stack([-self.K.fx * J[:, 0] / J[:, 2] + 640, -self.K.fy * J[:, 1] / J[:, 2] + 360], axis=1)
            events += g.update(i / 30, J, np.full(33, 0.99), {}, uv)
        return events

    def test_one_event_per_stroke_alternating(self):
        events = self.swipes(16, "natural")            # a stroke every 4 s, each way in turn
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0::2], [events[0]] * 2)
        self.assertNotEqual(events[0], events[1])

    def test_pointer_direction_is_the_opposite(self):
        flip = {"next": "prev", "prev": "next"}
        self.assertEqual(self.swipes(8, "pointer"), [flip[e] for e in self.swipes(8, "natural")])

    def fist(self, moving):
        g = Gestures(CFG["gestures"])
        J, uv = np.zeros((33, 3)), np.zeros((33, 2))
        J[12, 1], J[16, 1] = 1.4, 1.7
        uv[11], uv[12] = (500, 300), (700, 300)
        out = []
        for i in range(30 * 8):
            J[16, 0] = 0.1 * i / 30 if moving else 0.0
            out += [(i / 30, e) for e in g.update(i / 30, J, np.ones(33), {"right": True}, uv)]
        return out

    def test_fist_selects_once_after_the_hold(self):
        out = self.fist(moving=False)
        self.assertEqual([e for _, e in out], ["select"])
        self.assertAlmostEqual(out[0][0], CFG["gestures"]["fist_hold_s"], delta=0.1)

    def test_a_drifting_fist_does_not_select(self):
        self.assertEqual(self.fist(moving=True), [])


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Transport(unittest.TestCase):
    def setUp(self):
        self.ports = free_port(), free_port()
        self.net = Streamer("127.0.0.1", self.ports[0], image_width=4, mirror_port=self.ports[1])

    def connect(self, k):
        c = socket.create_connection(("127.0.0.1", self.ports[k]), timeout=2)
        self.addCleanup(c.close)
        end = time.time() + 2
        while self.ports[k] not in self.net.conns and time.time() < end:
            time.sleep(0.005)
        return c.makefile("rb")

    @staticmethod
    def packet(f):
        kind, n = struct.unpack(">cI", f.read(5))
        return kind, f.read(n)

    def test_packets_and_the_mirror_output_gets_no_images(self):
        main, mirror = self.connect(0), self.connect(1)
        img = np.zeros((2, 4, 3), np.uint8)
        img[0] = (255, 0, 0)                           # top row blue, in BGR
        mask = np.full((2, 3), 255, np.uint8)
        self.net.push({"seq": 1, "events": []}, (1.5, img), (1.5, mask))
        for f in (main, mirror):
            kind, body = self.packet(f)
            self.assertEqual((kind, json.loads(body)["seq"]), (b"J", 1))
            kind, body = self.packet(f)
            self.assertEqual((kind, struct.unpack(">dHH", body[:12])), (b"M", (1.5, 3, 2)))
            self.assertEqual(body[12:], mask.tobytes())
        kind, body = self.packet(main)
        self.assertEqual((kind, struct.unpack(">dHH", body[:12])), (b"R", (1.5, 4, 2)))
        self.assertEqual(body[12:], bytes(12) + bytes((0, 0, 255)) * 4)      # bottom row first, RGB
        self.net.push({"seq": 2, "events": []})
        self.assertEqual(self.packet(mirror)[0], b"J")                       # no image came in between

    def test_events_without_a_renderer_are_dropped(self):
        self.net.push({"seq": 1, "events": ["next"]})
        f = self.connect(0)
        self.net.push({"seq": 2, "events": ["select"]})
        events = []
        while "select" not in events:
            events += json.loads(self.packet(f)[1])["events"]
        self.assertEqual(events, ["select"])


if __name__ == "__main__":
    unittest.main()
