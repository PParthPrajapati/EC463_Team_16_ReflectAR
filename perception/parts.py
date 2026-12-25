"""Which pixels of the person are skin, which are the clothes they came in.

The person mask alone can't tell a hand from the shirt behind it, or where the user's own shirt
still shows beside a garment. Both are told apart here by colour: the shirt's is taken from the
middle of the torso, the skin's from the face, and each pixel goes to the nearer of the two.
"""
import cv2
import numpy as np

SKIN, ARM, OTHER, EDGE, WORN = 255, 235, 200, 165, 150          # values in the mask sent to the renderer (> 127: the person)
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
FACE = (2, 5, 10, 9)                                 # eyes and mouth corners
ARMS = ((13, 15, 19), (14, 16, 20))                  # elbow, wrist, index
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))      # of the hand model's 21 points
PALM = (0, 1, 5, 9, 13, 17)
SCRAP = 0.02                                         # of the torso's length squared: less of a hand than this is a scrap (a whole one has 0.03 to 0.045)


def chroma(bgr):
    f = bgr.astype(np.float32) + 4.0
    lb, lg, lr = cv2.split(cv2.log(f))
    return lr - lg, lb - lg, f.max(axis=2)


class Parts:
    def __init__(self, cfg=None):
        self.c = {"time_constant_s": 0.4, "min_contrast": 0.22, "shade": 0.42, **(cfg or {})}
        self.reset()

    def reset(self):
        self.skin = self.worn = None                 # (log R/G, log B/G, brightness)
        self.t = None
        self.had = None                              # the hands that were found in the last picture
        self.hid = {}                                # {side: when it was last hidden in a sleeve}

    def _learn(self, was, m, look, rate, jump):
        n = np.count_nonzero(m)
        if n < 25:
            return was
        now = np.array([np.median(v[m]) for v in look])
        if was is None:
            return now
        if np.abs(now[:2] - was[:2]).max() > jump:   # hair, a hand in front: not what it was
            return was
        return was + rate * (now - was)

    def __call__(self, t, bgr, person, uv, vis, hands=None):
        """person: 0..255 mask, any size of bgr's shape; uv in bgr's pixels, and the hands'
        21 points, {side: points}, of those that were found (handpose.HandTracker). The labelled mask at
        person's size, or None where skin and clothes are too alike to tell apart."""
        h, w = person.shape
        s = w / bgr.shape[1]
        img = cv2.GaussianBlur(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0)
        rg, bg, lum = look = chroma(img)
        u = uv * s
        sure = person > 200
        rate = 1.0 if self.t is None else 1.0 - np.exp(-min(max(t - self.t, 0.0), 0.5) / self.c["time_constant_s"])
        self.t = t
        span = float(np.linalg.norm(u[L_SH] - u[R_SH]))

        # the face, only while it is turned to the camera (left shoulder on the image's right)
        if vis[0] > 0.5 and u[L_SH, 0] - u[R_SH, 0] > 0.25 * np.linalg.norm(u[L_SH] - u[L_HIP]):
            m = np.zeros((h, w), np.uint8)
            q = u[list(FACE)]
            q = np.concatenate([q, q + [0, 0.12 * np.linalg.norm(u[7] - u[8])]])
            cv2.fillConvexPoly(m, cv2.convexHull(q.astype(np.int32)), 1)
            self.skin = self._learn(self.skin, (m > 0) & sure, look, rate, 0.25)
        q0 = u[[L_SH, R_SH]]
        m = np.zeros((h, w), np.uint8)
        q = u[[L_SH, R_SH, R_HIP, L_HIP]]
        q = q.mean(axis=0) + (q - q.mean(axis=0)) * 0.7
        cv2.fillConvexPoly(m, cv2.convexHull(q.astype(np.int32)), 1)
        for e, wr, k in ARMS:
            cv2.polylines(m, [np.int32([u[e], u[wr], 2 * u[k] - u[wr]])], False, 0, max(int(0.3 * span), 8))
        # (not in profile: there an arm lies across the torso, and its colour was taken for the shirt's)
        if self.worn is None or abs(u[L_SH, 0] - u[R_SH, 0]) > 0.45 * np.linalg.norm(q0.mean(axis=0) - u[[L_HIP, R_HIP]].mean(axis=0)):
            self.worn = self._learn(self.worn, (m > 0) & sure, look, rate, 0.6)
        if self.skin is None or self.worn is None:
            return None
        ax = self.skin[:2] - self.worn[:2]
        gap = float(ax @ ax)
        if gap < self.c["min_contrast"] ** 2:
            return None

        d = ((rg - self.worn[0]) * ax[0] + (bg - self.worn[1]) * ax[1]) / gap        # 0 = the shirt's colour, 1 = the skin's
        out = np.full((h, w), OTHER, np.uint8)                                       # hair, trousers, a belt
        out[(d < 0.6) & (lum > 0.4 * self.worn[2])] = WORN
        out[(d >= 0.6) & (d < 2.6) & (lum > 0.22 * self.skin[2]) & (lum < 3.0 * self.skin[2])] = SKIN
        # The camera's colour is coarser than its picture: beside a hand, dark trousers and shadows take on
        # the hand's. They are told by being far darker than the skin next to them.
        k = 2 * max(int(round(0.0125 * w)), 1) + 1                                   # (13 of 480 pixels)
        lit = cv2.dilate(cv2.erode(np.where(out == SKIN, lum, 0.0).astype(np.float32), np.ones((3, 3), np.uint8)), np.ones((k, k), np.uint8))
        out[(out == SKIN) & (lum < self.c["shade"] * lit)] = OTHER
        out = cv2.medianBlur(out, 5)
        # nor is a belt or a seam between the shirt's hem and the trousers a hand, though it may touch one
        r = max(int(round(0.0125 * w)), 1)
        below = cv2.dilate((out == WORN).astype(np.uint8), np.ones((r + 1, 1), np.uint8), anchor=(0, r))
        above = cv2.dilate((out == OTHER).astype(np.uint8), np.ones((r + 1, 1), np.uint8), anchor=(0, 0))
        out[(out == SKIN) & (below > 0) & (above > 0) & (lum < 0.75 * lit)] = OTHER
        # its outline evened out, and pinholes in it closed
        skin = cv2.GaussianBlur((out == SKIN).astype(np.float32), (7, 7), 1.5) > 0.5
        n, lab, st, _ = cv2.connectedComponentsWithStats((~skin).astype(np.uint8), connectivity=4)
        skin |= (st[:, cv2.CC_STAT_AREA] < 0.0005 * w * h)[lab]
        out[(out == SKIN) & ~skin] = EDGE
        out[skin] = SKIN
        # nor is a pale wall that shows through the mask's soft edge along a shoulder: between the shirt and
        # the room, brighter than the skin and not quite its colour (as the face's, it was drawn on the garment)
        k = np.ones((2 * r + 1,) * 2, np.uint8)
        rim = (cv2.dilate((person <= 127).astype(np.uint8), k) & cv2.dilate(((out == WORN) & sure).astype(np.uint8), k)) > 0
        out[(out == SKIN) & rim & (d < 0.9) & (lum > 1.4 * self.skin[2])] = EDGE
        # specks of skin colour, on a belt or along a hem, are no hand
        n, lab, st, _ = cv2.connectedComponentsWithStats((out == SKIN).astype(np.uint8), connectivity=4)
        few = st[:, cv2.CC_STAT_AREA] < 0.0008 * w * h
        # (nor is a longer piece of a dark belt: with no hand seen near it, or darker than hands are)
        hands_at = np.zeros((h, w), np.uint8)
        for i in range(15, 23):
            cv2.circle(hands_at, (int(u[i, 0]), int(u[i, 1])), max(int(0.035 * w), 1), 1, -1)
        size = st[:, cv2.CC_STAT_AREA]
        belt = np.bincount(lab[(below > 0) & (above > 0)], minlength=n) / size
        light = np.bincount(lab.ravel(), lum.ravel(), n) / size / self.skin[2]
        few |= (belt > 0.3) & (light < 0.75) & (np.bincount(lab[hands_at > 0], minlength=n) == 0)
        few |= (belt > 0.12) & (light < 0.4)
        few[0] = False
        out[(out == SKIN) & few[lab]] = OTHER
        # light on the hair, a belt's buckle: only the shirt itself is the shirt
        head = np.zeros((h, w), np.uint8)
        c = (u[7] + u[8]) / 2
        neck = c + 0.55 * ((u[L_SH] + u[R_SH]) / 2 - c)
        tall = 0.36 * float(np.linalg.norm(q0.mean(axis=0) - u[[L_HIP, R_HIP]].mean(axis=0)))      # (in profile the shoulders are no measure)
        cv2.circle(head, (int(c[0]), int(c[1])), int(max(tall / 2, 2)), 1, -1)
        out[(head > 0) & (out == WORN)] = OTHER
        # Next to the neck and the hands it can't be told from a pale wall at the mask's soft edge. That
        # is neither the person's (nothing of it is drawn over a garment) nor a shirt still to be covered.
        cv2.line(head, (int(c[0]), int(c[1])), (int(neck[0]), int(neck[1])), 1, int(max(0.6 * tall, 3)))        # (a neck is narrower: the shirt starts right beside it)
        # and beside the neck, above where a shirt reaches, a pale wall at the mask's soft edge is not
        up = q0.mean(axis=0) - u[[L_HIP, R_HIP]].mean(axis=0)
        across = max(abs(float(u[L_SH, 0] - u[R_SH, 0])) * 0.45, 0.15 * float(np.linalg.norm(up)))
        base = q0.mean(axis=0) + 0.24 * up
        # (leaning in, the head comes down in front of the shoulders and that is the shirt after all)
        mouth = float(np.dot((u[9] + u[10]) / 2 - q0.mean(axis=0), up)) / max(float(np.linalg.norm(up)), 1e-6)
        if mouth > 0.3 * abs(float(u[L_SH, 0] - u[R_SH, 0])):
            cv2.rectangle(head, (int(base[0] - across), 0), (int(base[0] + across), max(int(base[1]), 0)), 1, -1)
        out[(head > 0) & (out == WORN)] = EDGE
        # Nor is what hangs on to a hand: the mask is several pixels too wide there and takes in the
        # wall behind. The shirt is what joins up with the torso or a shoulder, by more than a thread.
        k = np.ones((2 * max(int(round(0.005 * w)), 1) + 1,) * 2, np.uint8)              # (5 of 480 pixels)
        worn = ((out == WORN) & (person > 127)).astype(np.uint8)                         # (not by way of the wall)
        _, lab = cv2.connectedComponents(cv2.erode(worn, k), connectivity=4)
        seed = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(seed, cv2.convexHull(q.astype(np.int32)), 1)
        for p in q0:
            cv2.circle(seed, (int(p[0]), int(p[1])), int(max(0.12 * np.linalg.norm(up), 3)), 1, -1)
        # (a hand laid on the shoulder cuts the sleeve off from it: that lies along the upper arm)
        for p, (e, _, _) in zip(q0, ARMS):
            cv2.line(seed, tuple(np.int32(p).tolist()), tuple(np.int32(p + 0.6 * (u[e] - p)).tolist()), 1, max(int(0.3 * np.linalg.norm(u[e] - p)), 1))
        real = np.zeros(lab.max() + 1, np.uint8)
        real[np.unique(lab[seed > 0])] = 1
        # (or what an arm laid across it cut off: a good piece, close to the torso, not a rim)
        axis = np.zeros((h, w), np.uint8)
        a, b = q0.mean(axis=0), u[[L_HIP, R_HIP]].mean(axis=0)
        cv2.line(axis, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, max(int(0.8 * np.linalg.norm(up)), 1))
        core = cv2.erode(worn, np.ones((2 * k.shape[0] - 1,) * 2, np.uint8))
        real[np.unique(lab[(core > 0) & (axis > 0)])] = 1
        real[0] = 0
        near = cv2.dilate(real[lab], np.ones((k.shape[0] + 2,) * 2, np.uint8))
        out[(worn > 0) & (near == 0)] = EDGE
        # A hand laid on the other arm is not to be taken for one with it: a long sleeve covers that arm
        # and not the hand. What lies along an arm, and not where a hand is, is the arm's.
        # Nor is the face or throat: a thumb held up under the chin drew that over the garment's collar.
        arm = np.zeros((h, w), np.uint8)
        hand = np.zeros((h, w), np.uint8)
        tall = float(np.linalg.norm(up))
        for shoulder, (e, wr, _) in zip((L_SH, R_SH), ARMS):
            cv2.polylines(arm, [np.int32([u[shoulder], u[e], u[wr]])], False, 1, max(int(0.48 * tall), 1))
        # (found for a picture or two, a hand turned away came out through the sleeve for just those)
        hands = hands or {}
        had, self.had = self.had, set(hands)
        hands = {a: p for a, p in hands.items() if (had is None or a in had) and t - self.hid.get(a, -1.0) > 0.3}
        thin = 1
        scrap, sure_hand = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        for (e, wr, k), pinky, thumb, side in zip(ARMS, (17, 18), (21, 22), ("left", "right")):
            p = hands.get(side)
            one = np.zeros((h, w), np.uint8)
            if p is not None:                        # finger by finger, and the wrist it comes out of the cuff by
                p = np.asarray(p, np.float32) * s
                long = float(max(np.linalg.norm(p[9] - p[0]), 0.8 * np.linalg.norm(p[5] - p[17]), 2.0))
                wide = max(int(0.32 * long), 2)
                cv2.fillConvexPoly(one, cv2.convexHull(np.int32(p[list(PALM)])), 1)
                for f in (*FINGERS, (*PALM, 0)):
                    cv2.polylines(one, [np.int32(p[list(f)])], False, 1, wide)
                back = u[e] - p[0]
                cv2.line(one, tuple(np.int32(p[0]).tolist()), tuple(np.int32(p[0] + back * min(0.35 * long / max(float(np.linalg.norm(back)), 1.0), 1.0)).tolist()), 1, max(int(0.6 * long), 2))
                thin = max(thin, int(0.16 * long))
                hand |= one
                sure_hand |= one
                continue
            wide = max(0.3 * tall, 1.4 * float(np.linalg.norm(u[k] - u[wr])))
            tips = [2.1 * u[k] - 1.1 * u[wr], u[wr], 1.9 * u[pinky] - 0.9 * u[wr], u[wr], 1.5 * u[thumb] - 0.5 * u[wr]]
            cv2.polylines(one, [np.int32(tips)], False, 1, max(int(wide), 1))
            # Side on, with the hand on the hip, the pose model's wrist is at the knuckles. A long sleeve then
            # reaches past the hand, and the little of it beyond that wrist stood in a hole in the sleeve.
            along = u[wr] - u[e]
            y, x = np.nonzero((one > 0) & (out == SKIN))
            off = [np.minimum(*(np.hypot(x - u[j, 0], y - u[j, 1]) for j in a[1:])) for a in ARMS]
            own = off[0] <= off[1] if e == ARMS[0][0] else off[1] <= off[0]      # (not the other hand, where they overlap)
            y, x = y[own], x[own]
            side_on = abs(u[L_SH, 0] - u[R_SH, 0]) < 0.45 * tall and along[1] > 0.7 * float(np.linalg.norm(along))
            if side_on and np.count_nonzero((x - u[wr, 0]) * along[0] + (y - u[wr, 1]) * along[1] > 0) < (1.5 if t - self.hid.get(side, -1.0) < 0.3 else 1.0) * SCRAP * tall * tall:
                scrap[y, x] = 1
                if len(x):
                    self.hid[side] = t
            else:
                hand |= one
        # (a small piece on its own is a finger spread wider than that)
        rest = ((out == SKIN) & (hand == 0)).astype(np.uint8)
        _, lab = cv2.connectedComponents(cv2.erode(rest, np.ones((3, 3), np.uint8)), connectivity=4)
        face = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(face, cv2.convexHull(np.int32(u[[0, *FACE]])), 1)
        face = np.unique(lab[face > 0])
        face = cv2.dilate(np.isin(lab, face[face > 0]).astype(np.uint8), np.ones((3, 3), np.uint8))
        arm = rest & (arm | face)
        if thin > 1:                                 # (nor is a rim along a finger the arm's, but one along a sleeve's hem is)
            k = np.ones((thin, thin), np.uint8)
            arm &= cv2.dilate(cv2.erode(arm, k), k) | (cv2.dilate(hand, np.ones((2 * thin + 3,) * 2, np.uint8)) == 0)
        n, lab, st, _ = cv2.connectedComponentsWithStats(arm, connectivity=4)
        big = st[:, cv2.CC_STAT_AREA] > 0.004 * tall * tall + 0.0015 * w * h
        big[0] = False
        out[big[lab]] = ARM
        out[(scrap > 0) & (sure_hand == 0) & (out == SKIN)] = ARM
        return np.where(person > 127, out, person // 2)
