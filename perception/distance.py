"""How far away the user is: calibration, fusion of the two distance cues, and the range check."""
import json, os, time
import numpy as np

from filters import OneEuro

DEPTH_CALIB = "calib/depth_calib.json"


def _fit(points, key):
    """z_true = a * z_raw + b: scale only from one point, scale + offset from two or more."""
    raw = np.array([p[key] for p in points]); true = np.array([p["d"] for p in points])
    if len(points) == 1 or np.ptp(raw) < 0.2:
        return float(np.sum(true * raw) / np.sum(raw * raw)), 0.0
    a, b = np.polyfit(raw, true, 1)
    return float(a), float(b)


def load_depth_calib():
    if os.path.exists(DEPTH_CALIB):
        d = json.load(open(DEPTH_CALIB))
        pts = d.get("points")
        if pts is None:                               # v1 file: a single 2-scale measurement
            m = d["measured_at_m"]
            pts = [{"d": m, "skel": m / d["skel_scale"], "da": m / d["da_scale"]}]
        sa, sb = _fit(pts, "skel")
        da, db = _fit(pts, "da")
        return {"skel": (sa, sb), "da": (da, db), "points": pts, "calibrated": True}
    return {"skel": (1.0, 0.0), "da": (1.0, 0.0), "points": [], "calibrated": False}


class DistanceCalibrator:
    """User stands at a tape-measured distance; each run adds one point (re-measuring a distance
    replaces it). Two points at different distances fit scale + offset for each cue."""

    def __init__(self, dist, cal, n=120):
        self.dist, self.n, self.cal, self.skel, self.da = dist, n, cal, [], []
        print(f"[calib] stand {dist:.2f} m from the camera, facing it, arms relaxed. Collecting {n} frames...")

    def add(self, z_skel, z_da):
        if z_da:
            self.skel.append(z_skel); self.da.append(z_da)
        if len(self.skel) >= self.n:
            pts = [p for p in self.cal["points"] if abs(p["d"] - self.dist) > 0.05]
            pts.append({"d": self.dist, "skel": float(np.median(self.skel)), "da": float(np.median(self.da)),
                        "date": time.strftime("%Y-%m-%d %H:%M")})
            json.dump({"points": sorted(pts, key=lambda p: p["d"])}, open(DEPTH_CALIB, "w"), indent=2)
            print(f"[calib] wrote {DEPTH_CALIB}: {pts}")
            print(f"[calib] fit skel={_fit(pts, 'skel')} da={_fit(pts, 'da')}")
            raise SystemExit(0)


class DistanceEstimator:
    """The user's distance from the camera: the skeleton-size cue fused with the depth map at the
    torso (webcam), or the measured depth alone (sensor), smoothed."""

    HOLD_S = 0.5                                      # keep the last depth reading this long through a dropout

    def __init__(self, cal, depth_cfg, sensor):
        self.cal, self.sensor = cal, sensor
        self.weight, self.offset = depth_cfg["fusion_weight"], depth_cfg["torso_surface_offset_m"]
        self.smooth = OneEuro(0.5, 0.3)
        self.last_da = (None, -1e9)
        self.raw = (None, None)                       # uncalibrated (skeleton, depth) cues, for DistanceCalibrator
        self.z_skel = self.z_da = None
        self.scale = 1.0

    def __call__(self, cue, samples, stamp):
        """cue: skeleton_distance(); samples: surface depths at the torso joints. Returns metres."""
        z_skel = self.cal["skel"][0] * cue + self.cal["skel"][1]
        if z_skel < 0.3:                              # outside the calibrated range (very close): unusable
            z_skel = None
        raw_da = float(np.median(samples)) + self.offset if samples else None
        z_da = self.cal["da"][0] * raw_da + self.cal["da"][1] if raw_da else None
        self.raw = (cue, raw_da)
        if z_da:
            self.last_da = (z_da, stamp)
        elif stamp - self.last_da[1] < self.HOLD_S:   # brief dropout (stale map during fast motion,
            z_da = self.last_da[0]                    # torso samples hit background): hold, don't switch cue
        if z_skel is None:
            z_skel = z_da if z_da else max(cue, 0.3)
        z = z_skel
        if self.sensor:                               # measured: nothing to fuse with
            z = z_da or z_skel
        elif self.cal["calibrated"] and z_da:
            # cues agree: blend; disagree: the skeleton cue is the one that glitches
            # (limbs out of frame, turned torso), so trust mono depth alone
            agree = 0.75 * z_da < z_skel < 1.33 * z_da
            z = self.weight * z_da + (1 - self.weight) * z_skel if agree else z_da
        self.z_skel, self.z_da, self.scale = z_skel, z_da, z / max(z_skel, 1e-3)
        return float(self.smooth(np.array([z]), stamp)[0])

    def reset(self):
        self.smooth.reset()


class RangeCheck:
    def __init__(self, lo, hi, hyst=0.05):
        self.lo, self.hi, self.h, self.state = lo, hi, hyst, "none"

    def __call__(self, d):
        if d is None:
            self.state = "none"
        elif d < self.lo - (self.h if self.state != "too_close" else -self.h):
            self.state = "too_close"
        elif d > self.hi + (self.h if self.state != "too_far" else -self.h):
            self.state = "too_far"
        else:
            self.state = "ok"
        return self.state
