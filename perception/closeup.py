"""Somebody so close that their head is out of the picture.

The pose model looks for a whole person. Without a head it folded the body up or read it back to front,
as sure of itself as ever, and soon lost it, with half a torso still in view. Two things help:

- the part of its crop that lies outside the picture is filled with the picture's edge, not with black.
  That alone gives the right answer for as long as both shoulders are about in view. It also makes the
  model see people where there are none, so it is only done for somebody already being tracked;
- the body is followed from picture to picture by what is on it (optical flow: how far it moved and how
  much it grew). An answer of the model that is far from there is not believed, and where there is none
  the last good pose is carried along, for at most three seconds.

Right at the lens only a sleeve is in view. What is carried along is put where the body's outline is seen
in each picture (edges, with the room behind ruled out by the depth camera), and the garment's arm is laid
along that edge (arms.beside_edge). Where there is nothing to follow, the pose waits as long as the depth
camera has something that near, and the model looks again where it last saw them well; it is believed when
two such looks agree.
"""
import math

import cv2
import numpy as np

NOSE, SHOULDERS = 0, (11, 12)
HULL = (11, 12, 13, 14, 23, 24)                  # what is followed: the torso and the upper arms
HEAD_OUT = 0.12                                  # the nose above this share of the picture's height, or past its sides: the head is being cut off
WIDE = 0.22                                      # shoulders at least this wide (of the picture): that is why
NEAREST = 2.0                                    # shoulders wider than this are nearer than anybody stands (about 0.12 m)
DRAWN = 0.7                                      # and wider than this (about 0.35 m) no garment is drawn
REACH = 27                                       # the outline is looked for this far from where the flow has it (px, picture 320 wide)
RIM = 0.15                                       # near the outline: this deep, in shoulder widths
FAR_M = 1.3                                      # nothing behind this belongs to somebody this close


def moved(M, P):
    return np.asarray(P) @ M[:, :2].T + M[:, 2]


class CloseUp:
    def __init__(self, pose, carry_s=3.0, blind_s=1.0):
        self.pose = pose
        self.carry_s, self.blind_s = carry_s, blind_s      # carried no longer than this, with and without measured depth
        self.reset()

    def reset(self):
        self.close, self.out, self.gray, self.roi, self.since, self.grown = False, None, None, None, None, 1.0
        self.over, self.rim, self.way, self.line = 1.0, None, None, None
        self.seen, self.turn = [], 0             # the last crops the model gave a good answer for, up close

    def __call__(self, bgr, stamp, depth=None):
        """depth: metres, 0 where unknown (any size, same view), or None. The pose model's result or None.
        A pose carried along has "grown": how much larger it is than when the model last saw it."""
        if not self.close:
            return self._keep(bgr, stamp, self.pose(bgr))
        gray, rgb = self._small(bgr), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.rim, self.out = None, {k: v for k, v in self.out.items() if k != "edge"}
        M = self._motion(gray, depth, bgr.shape)
        followed = M is not None
        if followed:
            M = self._outline(bgr, depth, M)
        if M is None and self._somebody(depth):      # beside the lens, nothing to follow: they wait where they left
            M = self._outline(bgr, depth, np.float64([[1, 0, 0], [0, 1, 0]]))
        if M is not None:
            uv = moved(M, self.out["uv"])
            k, turn = math.hypot(M[0, 0], M[1, 0]), math.atan2(M[1, 0], M[0, 0])
            c, side, rot = self.roi
            roi = (np.float32(moved(M, c)), side * k, rot + turn)
            res = self.pose.look(rgb, *roi, edge=True)
            if res is not None and self._apart(res["uv"], uv) < 0.3 and self._solid(res["uv"], depth, bgr.shape):
                return self._keep(bgr, stamp, {**res, **self._edge()}, gray)
        # (followed well there is no need to look elsewhere as well, but for one picture in four: three more runs)
        self.turn += 1
        search = not followed or self.turn % 4 == 0
        res = self._back(rgb, depth) if search else None
        if res is None and search:                              # the head back in the picture is found the usual way
            self.pose.roi = self.pose.last = None
            res = self.pose(bgr)
            if res is not None and not (self._head_in(res["uv"], *bgr.shape[:2])
                                        and (self._size(res["uv"]) > WIDE * bgr.shape[1] or not self._somebody(depth))):
                res = None
        if res is not None:
            return self._keep(bgr, stamp, res, gray)
        if M is None or stamp - self.since > (self.blind_s if depth is None else self.carry_s):
            self.reset()
            self.pose.roi = self.pose.last = None
            return None
        self.grown *= k
        A = np.vstack([self.out["seg_affine"], [0, 0, 1]])
        self.out = {**self.out, "uv": uv, "seg_affine": (M @ A).astype(np.float32), "grown": self.grown}
        self.gray, self.roi = gray, roi
        return self._drawable(bgr.shape)

    def _edge(self):
        """Where the body is seen to end, and which way is out, with one side of it in view: that is an arm's."""
        return {"edge": (self.line, self.way)} if self.rim is not None and np.linalg.norm(self.way) > 0.7 else {}

    def _drawable(self, shape):
        """The pose carried along, for a garment. As near as an arm passing the lens really is, the garment would
        be all round the renderer's camera: it is kept as far off as DRAWN, its outline on the user's all the same."""
        big = np.linalg.norm(self.out["uv"][11] - self.out["uv"][12]) / (DRAWN * shape[1])
        if self.rim is None or big <= 1.0:
            return {**self.out, **self._edge()}
        return {**self.out, **self._edge(), "uv": self.rim + (self.out["uv"] - self.rim) / big, "grown": self.grown / big}

    @staticmethod
    def _apart(a, b):
        """How far apart two poses' shoulders are, in shoulder widths."""
        s = list(SHOULDERS)
        return np.linalg.norm(a[s] - b[s], axis=1).max() / max(np.linalg.norm(b[11] - b[12]), 1.0)

    @staticmethod
    def _somebody(depth):
        """Something right in front of the camera (up close most of it is too near to be measured)."""
        return depth is not None and ((depth > 0.15) & (depth < 0.9)).mean() > 0.03

    def _back(self, rgb, depth):
        """Somebody coming back in front of the camera, their head still out of it: looked for where they were
        when last seen. Two looks have to agree, and there has to be a body there (see the top)."""
        if not self._somebody(depth) or len(self.seen) < 2:
            return None
        a, b = (self.pose.look(rgb, *self.seen[(self.turn * 3 + k) % len(self.seen)], edge=True) for k in (0, len(self.seen) // 2))
        if a is None or b is None or self._apart(a["uv"], b["uv"]) > 0.12:
            return None
        wide = np.linalg.norm(b["uv"][11] - b["uv"][12])
        return b if wide > WIDE * rgb.shape[1] and self._solid(b["uv"], depth, rgb.shape) else None

    def _solid(self, uv, depth, shape):
        """Is there a body, measured, where this pose has one? With only a sleeve in view, right at the lens,
        the model still answers, with anything."""
        if depth is None:
            return True
        on = np.zeros(depth.shape, np.uint8)
        P = uv[[11, 12, 24, 23]] * [depth.shape[1] / shape[1], depth.shape[0] / shape[0]]
        cv2.fillConvexPoly(on, cv2.convexHull(np.round(np.clip(P, -4000, 4000)).astype(np.int32)), 1)
        d = depth[on > 0]
        return on.mean() > 0.05 and ((d > 0.15) & (d < FAR_M)).mean() > 0.6

    def _keep(self, bgr, stamp, res, gray=None):
        """The model's own answer: what to go on from."""
        h, w = bgr.shape[:2]
        if res is None:
            self.reset()
            return None
        uv = res["uv"]
        self.close = bool(not self._head_in(uv, h, w) and self._size(uv) > WIDE * w)
        if self.close:                               # one shoulder may be out of the picture; without both there is no distance
            res = {**res, "vis": res["vis"].copy(), "close": True}
            res["vis"][list(SHOULDERS)] = np.maximum(res["vis"][list(SHOULDERS)], 0.6)
        self.out, self.roi, self.since, self.grown, self.over = res, self.pose.roi, stamp, 1.0, 1.0
        self.seen = (self.seen + [self.roi])[-12:] if self.close else []
        self.gray = (self._small(bgr) if gray is None else gray) if self.close else None
        return res

    @staticmethod
    def _size(uv):
        """About as wide as the shoulders, from the side too."""
        return max(np.linalg.norm(uv[11] - uv[12]), 0.6 * np.linalg.norm(uv[[11, 12]].mean(0) - uv[[23, 24]].mean(0)))

    @staticmethod
    def _head_in(uv, h, w):
        return HEAD_OUT * h < uv[NOSE, 1] and 0 < uv[NOSE, 0] < w

    @staticmethod
    def _small(bgr):
        return cv2.cvtColor(cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    def _motion(self, gray, depth, shape):
        """How the body went from the last picture to this one, as a 2x3 matrix (moved, grown, turned), or None:
        it can't be told, or nobody is there any more."""
        h, w = gray.shape
        on = self._on(self.out["uv"], h, w, self.out)
        if on.mean() < 0.02:
            return None
        P = cv2.goodFeaturesToTrack(self.gray, 200, 0.004, 5, mask=on)
        if P is None or len(P) < 12:
            return None
        lk = dict(winSize=(25, 25), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        Q, a, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, P, None, **lk)
        B, b, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, Q, None, **lk)
        ok = (a.ravel() == 1) & (b.ravel() == 1) & (np.linalg.norm((B - P)[:, 0], axis=1) < 1.0)
        P, Q = P[ok, 0], Q[ok, 0]
        if depth is not None and len(Q):             # points on the room behind stand still
            ij = np.clip((Q * [depth.shape[1] / w, depth.shape[0] / h]).astype(int), 0, [depth.shape[1] - 1, depth.shape[0] - 1])
            near = depth[ij[:, 1], ij[:, 0]] < FAR_M
            P, Q = P[near], Q[near]
        if len(P) < 12:
            return None
        # What is near the body's outline, first: an arm sliding past the lens turns its side to it, and the
        # middle of it goes much faster than its edge, where the user's own sleeve would come out.
        deep = cv2.distanceTransform(cv2.copyMakeBorder(self._person(self.out, h, w), 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 3)[1:-1, 1:-1]
        rim = deep[P[:, 1].astype(int), P[:, 0].astype(int)] < RIM * np.linalg.norm(self.out["uv"][11] - self.out["uv"][12]) / 2
        if rim.sum() >= 12:
            P, Q = P[rim], Q[rim]
        M, inl = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inl.sum() < max(10, 0.3 * len(P)) or not 0.8 < math.hypot(M[0, 0], M[1, 0]) < 1.25:
            return None
        # An arm sliding past the lens grows on and on, and the shoulder went off with it. What is refused
        # there has to shrink away first when they come back.
        k = math.hypot(M[0, 0], M[1, 0]) * self.over
        most = max(1.0, NEAREST * shape[1] / np.linalg.norm(self.out["uv"][11] - self.out["uv"][12]))
        self.over = max(k / most, 1.0) if k > 1.0 else 1.0
        if self.over > 1.0:
            M = np.hstack([np.eye(2), np.median((Q - P)[inl.ravel() == 1], axis=0)[:, None]])
        M[:, 2] *= 2.0                               # from the half-size picture to the whole
        if depth is not None:
            on = cv2.resize(self._on(moved(M, self.out["uv"]), h, w), (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if on.sum() < 0.02 * on.size or (depth[on] > FAR_M).mean() > 0.6:
                return None
        return M

    def _outline(self, bgr, depth, M):
        """The motion, corrected so that the body's outline falls on the edge that is seen there. The flow
        follows the cloth; round an arm turning past the lens the outline slides over the cloth, and what
        was carried along fell behind it by a hand's breadth."""
        h, w = 180, 320
        k = w / bgr.shape[1]
        small = cv2.GaussianBlur(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        gx, gy = cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1)
        A = k * (M @ np.vstack([self.out["seg_affine"], [0, 0, 1]]))
        seg = cv2.warpAffine(self.out["seg"].astype(np.float32), A.astype(np.float32), (w, h))
        C, _ = cv2.findContours((seg > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not C:
            return M
        c = max(C, key=len)[:, 0].astype(np.float32)
        if len(c) < 40:
            return M
        t = np.roll(c, -6, axis=0) - np.roll(c, 6, axis=0)
        n = np.stack([-t[:, 1], t[:, 0]], axis=1) / np.maximum(np.linalg.norm(t, axis=1), 1e-3)[:, None]
        inside = ((c > 3) & (c < [w - 4, h - 4])).all(axis=1)
        c, n = c[inside][::2], n[inside][::2]
        if len(c) < 30:
            return M
        # n: out of the body
        j = np.clip(np.round(c + 4 * n).astype(int), 0, [w - 1, h - 1])
        if seg[j[:, 1], j[:, 0]].mean() > 0.5:
            n = -n
        D = None if depth is None else cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        c, n = c[::len(c) // 30], n[::len(c) // 30]
        o, m = c.mean(axis=0), np.round(4 * n).astype(int)

        def fits(grow, S):
            """How well the outline, grown and then shifted by each of S, lies on edges in the picture."""
            p = np.round(o + grow * (c - o)).astype(int)[None] + S[:, None]
            at = lambda I, p: I[np.clip(p[..., 1], 0, h - 1), np.clip(p[..., 0], 0, w - 1)]
            f = np.minimum(np.abs(at(gx, p) * n[None, :, :1] + at(gy, p) * n[None, :, 1:]).max(axis=2) / 60.0, 1.0)
            if D is not None:                        # the room behind is not inside the outline, nor the body outside it
                out, inn = at(D, p + m[None]), at(D, p - m[None])
                f = f - ((out > 0.15) & (out < 0.9)) - (inn > FAR_M)
            return f.mean(axis=1) - 0.004 * np.linalg.norm(S, axis=1) - 0.5 * abs(math.log(grow))

        grid = lambda reach, step: np.stack(np.meshgrid(*[np.arange(-reach, reach + 1, step)] * 2), axis=-1).reshape(-1, 2)
        best, wide = (-9.0,), grid(REACH, 3)
        for grow in (0.9, 0.95, 1.0, 1.05, 1.1):
            f = fits(grow, wide)
            best = max(best, (float(f.max()), grow, wide[int(f.argmax())].tolist()))
        S = np.int64(best[2]) + grid(2, 1)
        f = fits(best[1], S)
        if f.max() < 0.25:
            return M
        grow, S = best[1], S[int(f.argmax())]
        self.way = n.mean(axis=0)
        self.line = (o + grow * (c - o) + S)[n @ self.way > 0.5 * np.linalg.norm(self.way)] / k
        self.rim, o = (o + S) / k, o / k             # the middle of the outline that is seen
        return np.hstack([grow * M[:, :2], (grow * (M[:, 2] - o) + o + S / k)[:, None]])

    @staticmethod
    def _on(uv, h, w, out=None):
        """The torso and upper arms in the half-size picture: round the joints, as far as an arm and its sleeve
        are thick, and where the model saw a person (moved along since): the room beside an arm has no
        measured depth to tell it by, and holding on to that left the pose standing there."""
        P = uv[list(HULL)] / 2
        r = 0.45 * np.linalg.norm(P[0] - P[1])
        P = (P[:, None] + r * np.float32([[1, 1], [1, -1], [-1, 1], [-1, -1]])).reshape(-1, 2)
        on = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(on, cv2.convexHull(np.round(np.clip(P, -4000, 4000)).astype(np.int32)), 255)
        if out is not None:
            on[cv2.erode(CloseUp._person(out, h, w), np.ones((7, 7), np.uint8)) == 0] = 0
        return on

    @staticmethod
    def _person(out, h, w):
        """Where the model saw a person, in the half-size picture."""
        return (cv2.warpAffine(out["seg"].astype(np.float32), out["seg_affine"] * np.float32(0.5), (w, h), flags=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
