"""The torso's depth, read off its whole front.

A shoulder's or a hip's depth was that of the few pixels round it: of a forearm or a hand passing in
front, of the sleeve's edge, of a fold. On somebody standing still one of the four then jumped by more
than 15 mm in every tenth picture, and a hip by 160 mm behind a passing hand, and everything hung on
the body jumped with it. A plane laid through the whole front, without the arms, moves only when the
body does. How far each joint's own surface is off that plane (a chest is not flat) is learnt slowly
from the same few pixels as before, while no arm is in front of them.
"""
import numpy as np

JOINTS = (11, 12, 23, 24)
ARMS = ((11, 13, 15, 17, 19), (12, 14, 16, 18, 20))      # shoulder, elbow, wrist, the hand's


def turned(Z, world, seen, near=(0.12, 0.22)):
    """Joint depths Z of somebody turned well away from the camera (from about 40 degrees). One shoulder
    then hides the other, and a hip the other hip: measured, the two are as good as equally far, and
    which one is nearer changed from picture to picture, throwing the body round by up to 180 degrees.
    The near side is measured right; the far one goes as far behind it as the pose model says, by how
    much that is at the shoulders. seen: the joints whose depth was measured; the rest, placed round
    the torso's middle, go back with it."""
    d = world[11, 2] - world[12, 2]
    k = np.clip((abs(d) - near[0]) / (near[1] - near[0]), 0.0, 1.0)
    k = k * k * (3.0 - 2.0 * k)
    if k <= 0.0:
        return Z
    Z, was = Z.copy(), Z[list(JOINTS)].mean()
    for a, b in ((11, 12), (23, 24)):
        a, b = (a, b) if d < 0 else (b, a)       # the near one, the far one
        Z[b] += k * (Z[a] + world[b, 2] - world[a, 2] - Z[b])
    rest = ~seen
    rest[list(JOINTS)] = False
    Z[rest] += Z[list(JOINTS)].mean() - was
    return Z


def _near(P, a, b, r):
    """Which of the points P are within r of the segment ab."""
    d = b - a
    f = np.clip(((P - a) @ d) / max(float(d @ d), 1e-6), 0.0, 1.0)
    return ((P - a - f[:, None] * d) ** 2).sum(axis=1) < r * r


class TorsoDepth:
    def __init__(self, cfg=None):
        self.c = {"grid": (13, 17),              # points across and down the front
                  "arm_m": 0.065, "hand_m": 0.085,       # half widths kept clear of, sleeve and all
                  "min_share": 0.2,              # of the points: with fewer in view the last plane is moved with the body
                  "off_m": 0.05,                 # further than this from the plane is something else
                  "time_constant_s": 0.25, "step_m": 0.03, **(cfg or {})}
        nu, nv = self.c["grid"]
        s, t = np.meshgrid(np.linspace(0.12, 0.88, nu), np.linspace(0.06, 0.94, nv))
        s, t = s.ravel(), t.ravel()
        self.w = np.stack([(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t], axis=1)      # of JOINTS
        self.reset()

    def reset(self):
        self.plane = None                        # 1/Z = plane . (x, y, 1), with x, y = (u - cx) / fx, (v - cy) / fy
        self.off, self.n = np.zeros(4), np.zeros(4)
        self.t = self.dist = None

    def __call__(self, t, uv, vis, dist, line, K, measured):
        """line(us, vs): the depth there (NaN where there is none). measured: each joint's own surface
        depth or None. Returns the four surface depths, or None before anything was seen."""
        dt, self.t = min(max(t - self.t, 0.0), 0.2) if self.t is not None else 0.0, t
        Q = uv[list(JOINTS)]
        px = K.fx / max(dist, 0.3)               # pixels per metre at the body
        P = self.w @ Q
        clear, cover = np.ones(len(P), bool), np.zeros(4, bool)
        for s, e, w, p, i in ARMS:
            if vis[w] < 0.3 and vis[e] < 0.3:
                continue
            S, E, W, H = uv[s], uv[e], uv[w], (uv[p] + uv[i]) / 2
            H = H + 0.8 * (H - W)
            for a, b, r in ((S + 0.35 * (E - S), E, "arm_m"), (E, W, "arm_m"), (W, H, "hand_m")):
                r = self.c[r] * px
                clear &= ~_near(P, a, b, r)
                cover |= _near(Q, a, b, r)
        z = np.asarray(line(P[:, 0], P[:, 1]), np.float64)
        ok = clear & np.isfinite(z) & (np.abs(z - dist) < 0.35)
        A = np.stack([(P[:, 0] - K.cx) / K.fx, (P[:, 1] - K.cy) / K.fy, np.ones(len(P))], axis=1)
        plane = self._fit(A, z, ok, dist)
        if plane is None:
            if self.plane is None:
                return None
            self.plane[2] += 1.0 / dist - 1.0 / self.dist
        else:
            self.plane = plane
        self.dist = dist
        q = np.stack([(Q[:, 0] - K.cx) / K.fx, (Q[:, 1] - K.cy) / K.fy, np.ones(4)], axis=1)
        at = 1.0 / np.clip(q @ self.plane, 0.2, 5.0)
        if plane is not None:
            for k, m in enumerate(measured):
                if m is None or cover[k]:
                    continue
                self.n[k] += 1
                g = max(1.0 / self.n[k], 1.0 - np.exp(-dt / self.c["time_constant_s"]))
                r = m - at[k] - self.off[k]
                self.off[k] += g * (r if self.n[k] < 4 else np.clip(r, -self.c["step_m"], self.c["step_m"]))
        self.cover = cover
        return at + self.off

    def _fit(self, A, z, ok, dist):
        c = self.c
        if ok.sum() < c["min_share"] * len(z):
            return None
        y = np.where(ok, 1.0 / np.where(ok, z, 1.0), 0.0)
        off = c["off_m"] / dist ** 2
        x = self.plane
        if x is not None:                        # what is left over from the last plane, moved to here
            x = x + [0.0, 0.0, float(np.median((y - A @ x)[ok]))]
        else:
            x = np.array([0.0, 0.0, float(np.median(y[ok]))])
        for _ in range(4):
            r = (y - A @ x) / off
            w = np.where(ok, np.clip(1.0 - (r / 1.6) ** 2, 0.0, None) ** 2, 0.0)
            if (w > 0).sum() < c["min_share"] * len(z):
                return None
            B = A * w[:, None]
            N = B.T @ A
            # (a turned body's front is a narrow strip: its slope is then held near the last one)
            s = 0.0004 * w.sum() * np.diag([1.0, 1.0, 0.0])
            x = np.linalg.solve(N + s, B.T @ y + s @ x)
        return x
