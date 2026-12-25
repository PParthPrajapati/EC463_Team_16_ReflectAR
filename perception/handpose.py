"""MediaPipe hand-landmark model, cropped from BlazePose wrist/index/pinky.

Tells a closed fist from an open hand for the 'select' gesture, and where exactly the hands are.
"""
import math
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import numpy as np
import cv2
from blazepose import roi_affine, sigmoid

HAND_SIZE = 224
# (mcp, tip) per finger: index, middle, ring, pinky
FINGERS = [(5, 8), (9, 12), (13, 16), (17, 20)]

# BlazePose landmark ids per side: wrist, pinky, index
POSE_HAND = {"left": (15, 17, 19), "right": (16, 18, 20)}


class HandPose:
    def __init__(self, backend):
        self.model = backend.load("hand_landmark_full", "pose")

    @staticmethod
    def roi_from_pose(uv, side):
        w, p, i = (uv[k] for k in POSE_HAND[side])
        mid = (2 * i + p) / 3.0
        v = mid - w
        n = float(np.hypot(*v))
        if n < 2:
            return None
        rot = math.pi / 2 - math.atan2(-v[1], v[0])
        center = w + 0.7 * v
        return center, 3.2 * n, rot

    def __call__(self, rgb, roi):
        center, side, rot = roi
        M = roi_affine(center, side, rot, HAND_SIZE)
        crop = cv2.warpAffine(rgb, M, (HAND_SIZE, HAND_SIZE),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        res = self.model((crop.astype(np.float32) / 255.0)[None])
        flag = float(res[1].ravel()[0])
        if flag > 1.0 or flag < 0.0:
            flag = float(sigmoid(flag))
        lm = res[0].reshape(21, 3)[:, :2]
        return {"score": flag, "curl": finger_curl(lm), "uv": lm @ M[:, :2].T + M[:, 2]}


# BlazePose's wrist, pinky, index and thumb -> the hand model's points
SAME = {"left": ((15, 0), (17, 17), (19, 5), (21, 2)), "right": ((16, 0), (18, 17), (20, 5), (22, 2))}


class HandFix:
    """Moves BlazePose's points on the hands to where the hand model sees them, which is steadier by
    half and right where arms cross. Eased in and out: a hand found or lost doesn't make the arm jump."""

    def __init__(self, time_constant_s=0.12):
        self.tau = time_constant_s
        self.reset()

    def reset(self):
        self.t, self.off, self.w = None, {}, {"left": 0.0, "right": 0.0}

    def __call__(self, t, uv, found):
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.5)
        self.t = t
        out = uv.copy()
        for side, pairs in SAME.items():
            of = [a for a, _ in pairs]
            if side in found:
                self.off[side] = found[side][[b for _, b in pairs]] - uv[of]
            goal = 1.0 if side in found else 0.0
            self.w[side] += (goal - self.w[side]) * (1.0 - math.exp(-dt / self.tau))
            if side in self.off:
                out[of] = uv[of] + self.w[side] * self.off[side]
        return out


class HandTracker:
    """Both hands' 21 points in the picture, each looked for where it was in the last one.

    BlazePose's own three points on a hand are up to a hand's width off with the arms crossed, and
    turned by as much as 40 degrees; from there the model finds some hands and not others. Once
    found, a hand's own points say where to look next."""

    def __init__(self, hands, min_score=0.7, wait_s=None):
        """wait_s: how long a picture waits for its hands. A look takes a millisecond or two, but now and
        then the Neural Engine takes half a second over one, and the garment stood still that long."""
        self.hands, self.min_score, self.wait_s = hands, min_score, wait_s
        self.pool = ThreadPoolExecutor(1, "hands")
        self.reset()

    def reset(self):
        self.last, self.at, self.turn, self.job = {}, None, 0, None

    @staticmethod
    def roi_from_points(p):
        v = p[9] - p[0]                              # wrist -> middle knuckle
        n = float(np.hypot(*v))
        if n < 2:
            return None
        c, s = v / n
        q = p @ np.array([[c, -s], [s, c]])          # along the hand, across it
        lo, hi = q.min(axis=0), q.max(axis=0)
        mid = (lo + hi) / 2
        return np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]]), 1.6 * float((hi - lo).max()), math.pi / 2 - math.atan2(-v[1], v[0])

    def __call__(self, rgb, uv, sides):
        """{side: 21 points} of those of `sides` that are found; while a look is late, the last ones,
        carried along by the wrists."""
        if self.job is None:
            self.job = self.pool.submit(self._look, rgb, uv, sides, self.last, self.turn), uv
        look, at = self.job
        try:
            self.last, self.at = look.result(self.wait_s), at
            self.job, self.turn = None, self.turn + 1
        except TimeoutError:
            pass
        return {s: p + (uv[POSE_HAND[s][0]] - self.at[POSE_HAND[s][0]]) for s, p in self.last.items() if s in sides}

    def _look(self, rgb, uv, sides, last, turn):
        out = {}
        for side in sides:
            pose = HandPose.roi_from_pose(uv, side)
            w, p, i = (uv[k] for k in POSE_HAND[side])
            size = np.hypot(*(uv[13 if side == "left" else 14] - w)) + np.hypot(*((p + i) / 2 - w))      # the forearm and hand
            tries = [self.roi_from_points(last[side])] if side in last else []
            if pose is not None:                     # (one more way to look in each picture, in turn)
                c, a, rot = pose
                tries += [pose, ((c, a, rot - 0.6), (c, a, rot + 0.6), (c, 1.4 * a, rot))[turn % 3]]
            for roi in tries:
                if roi is None or roi[1] < 8:
                    continue
                h = self.hands(rgb, roi)
                # (near this wrist: not the other hand, where they cross)
                if h["score"] > self.min_score and np.hypot(*(h["uv"][0] - w)) < 0.5 * size:
                    out[side] = h["uv"]
                    break
        if len(out) == 2:                            # both on the one hand: it is the nearer wrist's
            a, b = out["left"], out["right"]
            if np.hypot(*(a - b).T).mean() < 0.35 * np.hypot(*(a[9] - a[0])):
                far = max(out, key=lambda k: np.hypot(*(out[k][0] - uv[POSE_HAND[k][0]])))
                del out[far]
        return out


def finger_curl(pts):
    """Per finger: |tip-wrist| / |mcp-wrist|. ~2 when extended, <1.3 when curled."""
    w = pts[0]
    return np.array([np.linalg.norm(pts[t] - w) / max(np.linalg.norm(pts[m] - w), 1e-3)
                     for m, t in FINGERS])


def is_fist(hand, min_score=0.6):
    if hand is None or hand["score"] < min_score:
        return None                       # unknown
    curled = int(np.sum(hand["curl"] < 1.3))
    extended = int(np.sum(hand["curl"] > 1.6))
    if curled >= 3:
        return True
    if extended >= 3:
        return False
    return None
