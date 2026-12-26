"""Arms that keep their length.

A joint's pixel is good to a couple of centimetres, but the depth under it is that of whatever is
in front there. With an arm pointed at the camera, or the arms crossed, that is a hand and not the
elbow behind it: the upper arm then measured 0.5 m and the forearm 0.03 m, and a sleeve cut for the
real arm folded up round the one and hung far past the hand of the other. The bones' lengths are
learnt while an arm is seen side on, and joints that would break them are moved, mostly along their
lines of sight, no further than it takes.
"""
import numpy as np

ARM_R = 0.07                                      # an upper arm's radius with its sleeve, metres
NEAR_M = 0.30                                     # an elbow out of the picture is put no nearer to the camera than this
SHARE = (0.55, 0.47)                              # of the torso's length: a usual build's, until the arms are measured
ARMS = ((11, 13, 15, (17, 19, 21)), (12, 14, 16, (18, 20, 22)))      # shoulder, elbow, wrist, the hand's


class ArmsOutside:
    """An arm whose elbow is below the picture, or beside it, on somebody close.

    Where it is then is the pose model's guess, pixel and depth. With the user at the lens the guess was too
    short, and an arm of the right length could only be had by pointing it at the camera: one looked up the
    sleeve. The arm keeps the shape it was last seen in, turned the way its upper end goes in the picture.
    How near the elbow is, is a guess even then: 17 cm from the lens the sleeve filled half the picture."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.kept = {}

    def __call__(self, P, uv, K, size, close):
        """P: joints in the camera's frame; size: the picture's (width, height)."""
        out = P
        for s, e, w, hand in ARMS:
            if np.all(uv[e] > 0) and np.all(uv[e] < size):
                self.kept[s] = P[e] - P[s], P[[w, *hand]] - P[e]
                continue
            if not close or s not in self.kept:
                continue
            bone, rest = self.kept[s]
            z = max(P[s][2] + bone[2], min(NEAR_M, P[s][2]))
            across = bone @ bone - (z - P[s][2]) ** 2        # what is left of the bone's length, across the picture
            if z < 0.15:
                continue
            # the elbow: that far off, on the line it is seen along, a bone's length from the shoulder
            f, c = np.array([K.fx, K.fy]), np.array([K.cx, K.cy])
            a, b = (uv[s] - c) / f * z - P[s][:2], (uv[e] - uv[s]) / f * z
            A, B, C = b @ b, a @ b, a @ a - across
            if A < 1e-9 or B * B - A * C < 0.0:
                continue
            if out is P:
                out = P.copy()
            out[e] = [*(P[s][:2] + a + b * (np.sqrt(B * B - A * C) - B) / A), z]
            out[[w, *hand]] = out[e] + rest
        return out


def beside_edge(P, K, edge, slack_m, short_m=0.0):
    """The body moved sideways so that its outer arm lies where the user's is seen to end: an arm's radius
    inside that edge. edge: (points on it, the way out of the body), in the picture. It may lie slack_m too far
    out, but only short_m too far in: there the user's own sleeve comes out beside the garment's. A sleeve's hem
    stands off the arm: most of the edge has to be covered, not its middle."""
    at, way = np.atleast_2d(edge[0]), edge[1]
    way = way / np.linalg.norm(way)
    f, c = np.array([K.fx, K.fy]), np.array([K.cx, K.cy])
    best = None
    for s, e, *_ in ARMS:
        if min(P[s][2], P[e][2]) < 0.1:
            continue
        a, b = (P[j][:2] / P[j][2] * f + c for j in (s, e))
        u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        t = np.clip((at - a) @ u / max(np.linalg.norm(b - a), 1e-6), 0.0, 1.0)
        z = P[s][2] + t * (P[e][2] - P[s][2])
        gap = float(np.percentile((at - a - t[:, None] * (b - a)) @ way * z / K.fx, 80))      # from the middle of the arm out to the edge
        if best is None or gap < best:
            best = gap
    if best is None:
        return P
    move = best - np.clip(best, ARM_R - slack_m, ARM_R + short_m)
    return P + np.array([*(way * np.clip(move, -0.25, 0.25)), 0.0])


class ArmLengths:
    def __init__(self, cfg=None):
        self.c = {"slack": 0.06,                 # a bone may measure this share off its length: noise, not an error
                  "min_samples": 15, "time_constant_s": 3.0,
                  "elbow_m": (0.015, 0.12), "wrist_m": (0.012, 0.04),      # how sure a joint is across and along its line of sight
                  "bone_m": 0.006, "side_m": 0.1, **(cfg or {})}
        self.reset()

    def reset(self):
        self.len = None                          # upper arm, forearm (both arms' together)
        self.used = None                         # the same, or the guess until then
        self.seen = []
        self.t = None

    def _learn(self, t, P, vis):
        dt, self.t = min(max(t - self.t, 0.0), 0.2) if self.t is not None else 0.0, t
        for s, e, w, _ in ARMS:
            if min(vis[s], vis[e], vis[w]) < 0.9:
                continue
            b = np.array([P[e] - P[s], P[w] - P[e]])
            n = np.linalg.norm(b, axis=1)
            if np.any(np.abs(b[:, 2]) > 0.35 * n) or not (0.18 < n[0] < 0.45 and 0.15 < n[1] < 0.4):
                continue
            if self.len is None:
                self.seen.append(n)
                if len(self.seen) >= self.c["min_samples"]:
                    self.len = np.median(self.seen, axis=0)
            else:                                # towards the median: a step each way, however far off
                self.len = self.len + np.clip(n - self.len, -0.02, 0.02) * (1.0 - np.exp(-dt / self.c["time_constant_s"]))

    def __call__(self, t, P, vis, world=None):
        """P: joints in the camera's frame (camera at the origin); world: the pose model's own.
        Returns them with the arms put right."""
        self._learn(t, P, vis)
        lens, slack = self.len, self.c["slack"]
        if lens is None:                         # a guess, held loosely
            self.used = None
            if min(vis[[11, 12, 23, 24]]) < 0.5:
                return P
            torso = float(np.linalg.norm((P[11] + P[12] - P[23] - P[24]) / 2))
            if not 0.35 < torso < 0.7:
                return P
            lens, slack = np.array(SHARE) * torso, 2.5 * slack
        self.used = lens
        lo, hi = lens * (1.0 - slack), lens * (1.0 + slack)
        out = P
        for s, e, w, hand in ARMS:
            n = np.linalg.norm([P[e] - P[s], P[w] - P[e]], axis=1)
            if np.all((n >= lo) & (n <= hi)):
                continue
            # An arm seen end on is as long with its elbow nearer as with it farther, and noise chose
            # between the two, 40 cm apart. The pose model does not know how far, but it knows which.
            E, W, cost = self._solve(P[s], P[e], P[w], lo, hi)
            if world is not None:
                rel, sure = float(world[e, 2] - world[s, 2]), self.c["side_m"]
                cost += ((E[2] - P[s][2] - rel) / sure) ** 2
                there = P[e] * (P[s][2] + np.sign(rel) * lens[0] * 0.7) / P[e][2]
                E1, W1, cost1 = self._solve(P[s], P[e], P[w], lo, hi, np.concatenate([there, P[w]]))
                if cost1 + ((E1[2] - P[s][2] - rel) / sure) ** 2 < cost:
                    E, W = E1, W1
            if out is P:
                out = P.copy()
            out[e], out[w] = E, W
            out[list(hand)] += W - P[w]
        return out

    def _solve(self, S, E0, W0, lo, hi, start=None):
        """Least squares: the bones within their lengths, the joints as near as can be to where they were seen.
        From start (as seen, if None) to the nearest answer; returns the elbow, the wrist and the misfit."""
        prior = np.zeros((6, 6))
        for k, (q, (across, along)) in enumerate(((E0, self.c["elbow_m"]), (W0, self.c["wrist_m"]))):
            d = q / np.linalg.norm(q)
            prior[3 * k:3 * k + 3, 3 * k:3 * k + 3] = (np.eye(3) - np.outer(d, d)) / across ** 2 + np.outer(d, d) / along ** 2
        x0 = np.concatenate([E0, W0])
        x = x0.copy() if start is None else start.copy()
        k = 1.0 / self.c["bone_m"] ** 2
        at = [None, None]                        # the limit a bone has met: it is held to it, or the steps go to and fro over it
        best, least = x, np.inf
        for _ in range(16):
            A, b = prior.copy(), prior @ (x0 - x)
            cost = float((x - x0) @ prior @ (x - x0))
            for i, (v, J) in enumerate(((x[:3] - S, (1.0, 0.0)), (x[3:] - x[:3], (-1.0, 1.0)))):
                n = max(float(np.linalg.norm(v)), 1e-3)
                out = n - min(max(n, lo[i]), hi[i])
                cost += k * out * out
                if out != 0.0:
                    at[i] = lo[i] if out < 0 else hi[i]
                elif at[i] is None:
                    continue
                g = np.concatenate([J[0] * v / n, J[1] * v / n])
                A += k * np.outer(g, g)
                b -= k * (n - at[i]) * g
            if cost < least:
                best, least = x.copy(), cost
            step = np.linalg.solve(A, b)
            m = float(np.abs(step).max())
            if m < 1e-4:
                break
            x = x + step * min(1.0, 0.08 / m)
        return best[:3], best[3:], least
