"""ReflectAR perception service.

Camera -> BlazePose (OpenVINO) + metric depth -> 3D joints/eye in the
Mirror frame -> gestures + range check -> TCP stream to the renderer.

Depth comes from an Intel RealSense when one is connected (measured, aligned to the colour
frame; see realsense.py), otherwise from a webcam + Depth Anything mono depth fused with the
skeleton-size cue.

The wire format is described in transport.py.

Latency: each 'J' frame carries joint positions *and velocities* at the frame's capture time
't' plus its send time 't_send'; the renderer extrapolates them to the moment each rendered frame
reaches the screen (see filters.RayPredictor, TrackingClient.Predict).

Run:  .venv/bin/python server.py [--snapshot debug.jpg] [--no-image]
      (macOS with a RealSense: sudo .venv/bin/python server.py)
"""
import argparse, json, os, signal, sys, threading, time
if sys.platform == "win32":                          # MSMF otherwise takes seconds to open a webcam
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import numpy as np
import cv2

from backend import Backend, warmup
from blazepose import BlazePose, DET_SIZE, LM_SIZE, frame_mask
from handpose import HandPose, HandTracker, HandFix, HAND_SIZE, is_fist
from closeup import CloseUp
from depth import MonoDepth, IN_H, IN_W
from distance import DistanceCalibrator, DistanceEstimator, RangeCheck, load_depth_calib
from filters import BodyPredictor, RayPredictor
from geometry import Intrinsics, skeleton_distance, CameraToMirror
from gestures import Gestures, SIDES
from arms import ArmLengths, ArmsOutside, beside_edge
from bodyshape import BodyShape
from parts import EDGE, OTHER, Parts
from torso import TorsoDepth, turned
from transport import Streamer
from webcam import Camera
import realsense
import camtilt

L_EYE, R_EYE = 2, 5
L_HIP, R_HIP = 23, 24
TORSO = (11, 12, L_HIP, R_HIP)
FACE = range(0, 11)
HANDS = range(15, 23)                                # wrists and the hands' own
LOST_S = 1.0                                         # filters and body shape restart after this long without a user
IDLE_S = 3.0                                         # tracking and depth slow down after this long without a user


class HandWorker:
    """Fist classifier off the critical path. Only the 5 s select-hold uses it, so the main
    loop takes the newest result (one frame old) instead of waiting ~5 ms per raised hand."""

    def __init__(self, hands):
        self.hands = hands
        self.cond = threading.Condition()
        self.job = None
        self.asked = 0                               # counts up when the hands go down: older results are void
        self.fists, self.ms = {}, 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, bgr, rois):
        """rois: {side: roi} for the raised hands; returns the newest fist state for those sides."""
        with self.cond:
            if rois:
                self.job = (bgr, rois)
                self.cond.notify()
            else:
                self.job, self.fists = None, {}
                self.asked += 1
            return {s: v for s, v in self.fists.items() if s in rois}

    def _loop(self):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None)
                (bgr, rois), self.job, asked = self.job, None, self.asked
            t0 = time.perf_counter()
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                fists = {side: is_fist(self.hands(rgb, roi)) for side, roi in rois.items()}
            except Exception as e:                   # a hand half out of the picture: no fist, and carry on
                print(f"[hands] {type(e).__name__}: {e}", flush=True)
                fists = {}
            with self.cond:
                if asked == self.asked:
                    self.fists = fists
            self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t0) * 1000


def open_source(args, cfg, backend):
    """The camera (or a recording of one) and its depth: (camera, depth, whether the depth is measured)."""
    cc, comp = cfg["camera"], cfg.get("compute", {})
    source = "recording" if args.recording else "webcam" if args.video else cc.get("source", "auto")
    if source == "auto":
        source = "realsense" if realsense.available() else "webcam"
    if source == "recording":
        import recorded
        cam = recorded.RecordedCamera(args.recording, args.frames)
        print(f"[cam] {cam.desc}")
        return cam, realsense.SensorDepth(cam), True
    if source == "realsense":
        if args.calib_dist:
            raise SystemExit("--calib-dist is only for the webcam: the RealSense measures distance directly")
        cam = realsense.open_camera(cc.get("realsense", {}))
        print(f"[cam] RealSense: {cam.desc}")
        if not cam.usb.startswith("3"):
            print("[cam] WARNING: RealSense is on a USB 2 link, so it runs at reduced resolution and frame "
                  "rate; plug it into a USB 3 port with a USB 3 cable for 60 fps colour + 90 fps depth")
        return cam, realsense.SensorDepth(cam), True
    depth = MonoDepth(backend, max_hz=comp.get("depth_max_hz", 12.0), idle_hz=comp.get("depth_idle_hz", 0.5))
    warmup(depth.model, (1, 3, IN_H, IN_W))
    return Camera(cc["index"], cc["width"], cc["height"], args.video, cc.get("api", "auto")), depth, False


class Tracker:
    """Turns each frame's landmarks into the tracking message: distance, filtered joints and eye
    in the Mirror frame, the body's shape, and gestures."""

    def __init__(self, cfg, args, K, W, H, depth, sensor, hands, cal, hand_points=None):
        self.cfg, self.args, self.K, self.W, self.H = cfg, args, K, W, H
        self.depth, self.sensor, self.hands = depth, sensor, hands
        self.offsets = cfg["depth"]
        self.to_mirror = CameraToMirror(cfg["camera_pose"])
        self.distance = DistanceEstimator(cal, cfg["depth"], sensor)
        self.calib = DistanceCalibrator(args.calib_dist, cal) if args.calib_dist else None
        self.f_joints = BodyPredictor(**cfg["filters"]["joints"])
        self.f_eye = RayPredictor(**cfg["filters"]["eye"])
        self.gest = Gestures(cfg["gestures"])
        self.shape = BodyShape(cfg.get("shape")) if sensor else None    # the user's build, from measured depth
        self.arms = ArmLengths(cfg.get("arms"))
        self.arms_out = ArmsOutside()
        self.torso = TorsoDepth(cfg.get("torso"))
        self.parts = Parts(cfg.get("parts"))         # skin and the clothes they came in, by colour
        self.range = RangeCheck(*cfg["range_m"])
        self.hand_points, self.found_hands = hand_points, {}      # the hands' 21 points, {side: points}
        self.hand_fix = HandFix()
        self.fists = {}
        self.last_seen, self.modelled = 0.0, 1.0

    def message(self, t_cap, seq):
        """A message with nobody in it; update() fills in the user."""
        pose = self.cfg["camera_pose"]
        return {"t": t_cap, "seq": seq, "sensor": self.sensor, "tracked": False, "range": "none", "dist": 0.0,
                "events": [], "fist_progress": 0.0, "fist_hand": "", "swipe_progress": 0.0,
                "cam": {**self.K.as_dict(), "pos": pose["pos_m"], "tilt": pose.get("tilt_down_deg", 0.0)},
                "screen": self.cfg["screen"], "predict": self.cfg.get("predict", {})}

    def update(self, msg, frame, stamp, res):
        """res: BlazePose's landmarks for this frame, or None."""
        self.fists = {}
        cue = skeleton_distance(res["uv"], res["world"], res["vis"], self.K) if res else None
        if cue is None:
            self.lost(stamp)
            return
        uv, world, vis = res["uv"], res["world"], res["vis"]
        if self.hand_points:
            self.found_hands = self.hand_points(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), uv, [s for s, (w, _) in SIDES.items() if vis[w] > 0.5])
        seen, uv = uv, self.hand_fix(stamp, uv, self.found_hands)
        samples = [self.depth.sample(*uv[i], self.W, self.H) for i in TORSO if vis[i] > 0.5]
        if "grown" in res:                           # too close for the pose model, and for the depth camera too: by its size
            dist = float(self.distance.smooth(np.array([max(self.modelled / res["grown"], 0.2)]), stamp)[0])
        else:
            dist = self.modelled = self.distance(cue, [s for s in samples if s], stamp)
        if self.calib is not None:
            self.calib.add(*self.distance.raw)

        P_c = self.arms(stamp, self._joints(stamp, uv, world, vis * ("grown" not in res), dist), vis, world)
        P_c = self.arms_out(P_c, uv, self.K, (self.W, self.H), res.get("close", False))
        if "edge" in res:
            P_c = beside_edge(P_c, self.K, res["edge"], 0.01 if "grown" in res else 0.02)
        # filtered in the camera's frame, where depth noise and pixel noise are separate
        P_f, V_f = self.f_joints(P_c, stamp, vis)
        P_m, V_m = self.to_mirror(P_f), self.to_mirror.direction(V_f)
        eye, eye_v = self.f_eye((P_c[L_EYE] + P_c[R_EYE]) / 2, stamp)
        eye, eye_v = self.to_mirror(eye), self.to_mirror.direction(eye_v)
        lo, hi = self.cfg["range_m"]
        if self.sensor and not self.args.no_shape and lo <= dist <= hi:
            msg["shape"] = self.shape.update(stamp, lambda us, vs: self.depth.line(us, vs, self.W, self.H),
                                             uv, P_c, vis, self.K.fx, self.K.fy)
        if self.arms.used is not None:
            msg["arms"] = np.round(self.arms.used, 4).tolist()
        self.fists = self.hands.submit(frame, self._raised_hands(seen, vis, P_m))
        d = self.distance
        msg.update(tracked=True, range=self.range(dist), dist=dist,
                   joints=np.round(P_m, 4).ravel().tolist(),
                   vel=np.round(V_m, 3).ravel().tolist(),
                   vis=np.round(vis, 3).tolist(),
                   eye=np.round(eye, 4).tolist(),
                   eye_vel=np.round(eye_v, 3).tolist(),
                   z_skel=round(d.z_skel, 3), z_da=round(d.z_da or 0.0, 3), scale=round(d.scale, 3))
        self._gestures(msg, stamp, P_m, vis, seen)
        self.last_seen = stamp

    def _joints(self, t, uv, world, vis, dist):
        """Camera-frame joints: depth from BlazePose's relative z, x/y back-projected from the
        pixels, so the 3D skeleton always lands exactly on the person in the image."""
        K, off = self.K, self.offsets
        Z = np.maximum(dist + (world[:, 2] - world[list(TORSO), 2].mean()), 0.2)
        if self.sensor:
            # a deeper body's centre is further behind its surface than the default says
            hip_half = float(np.linalg.norm(world[L_HIP] - world[R_HIP])) / 2
            hip_off = self.shape.hip_offset(hip_half, off["torso_surface_offset_m"])
            # measured depth wherever the joint's pixel lands on the body near where BlazePose
            # puts it; the relative-z guess fills joints that are hidden or off the depth map
            own, seen = {}, np.zeros(len(Z), bool)
            for i in range(len(Z)):
                # (BlazePose flattens an arm pointed at the camera: the hand is up to half a metre nearer
                # than it says, and nothing else is in front of a hand that is seen)
                near = {"near": 0.65} if i in HANDS else {}
                z = self.depth.joint(*uv[i], self.W, self.H, Z[i], **near) if vis[i] > 0.5 else None
                if i in TORSO:
                    own[i] = z
                elif z is not None:
                    seen[i] = True
                    Z[i] = z + (off["face_surface_offset_m"] if i in FACE else
                                off["limb_surface_offset_m"])
            front = self.torso(t, uv, vis, dist, lambda us, vs: self.depth.line(us, vs, self.W, self.H), K, [own[i] for i in TORSO])
            if front is not None:
                Z[list(TORSO)] = front + np.array([off["torso_surface_offset_m"]] * 2 + [hip_off] * 2)
                Z = turned(Z, world, seen)
        return np.stack([(uv[:, 0] - K.cx) * Z / K.fx, (uv[:, 1] - K.cy) * Z / K.fy, Z], axis=1)

    @staticmethod
    def _raised_hands(uv, vis, P_m):
        """{side: image region} of the hands held up, the only ones the fist gesture needs."""
        rois = {}
        for side, (wrist, shoulder) in SIDES.items():
            if vis[wrist] > 0.5 and P_m[wrist, 1] > P_m[shoulder, 1] - 0.05:
                roi = HandPose.roi_from_pose(uv, side)
                if roi is not None:
                    rois[side] = roi
        return rois

    def _gestures(self, msg, stamp, P_m, vis, uv):
        gest = self.gest
        if self.range.state != "ok":
            gest.reset()
            return
        msg["events"] = gest.update(stamp, P_m, vis, self.fists, uv)
        if self.args.no_gestures:
            msg["events"] = []
            gest.reset()
        msg["fist_progress"] = round(gest.progress, 3)
        msg["fist_hand"] = gest.fist_side or ""
        msg["swipe_progress"] = round(gest.swipe_progress, 3)

    def lost(self, stamp):
        self.range(None)
        self.gest.reset()
        if stamp - self.last_seen > LOST_S:
            if self.shape:
                self.shape.reset()
            self.f_joints.reset()
            self.f_eye.reset()
            self.distance.reset()
            self.parts.reset()
            self.arms.reset()
            self.arms_out.reset()
            self.torso.reset()
            if self.hand_points:
                self.hand_points.reset()
            self.hand_fix.reset()


def write_snapshot(path, frame, res, msg, fists):
    """An annotated debug frame: the landmarks (green = visible), range, distance and fists."""
    dbg = frame.copy()
    if res:
        for (u, v), c in zip(res["uv"], res["vis"]):
            cv2.circle(dbg, (int(u), int(v)), 4, (0, 255, 0) if c > 0.5 else (0, 0, 255), -1)
    cv2.putText(dbg, f"{msg['range']} {msg['dist']:.2f}m {fists}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imwrite(path, dbg)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="calib/config.json")
    ap.add_argument("--snapshot", help="write an annotated debug frame here every second")
    ap.add_argument("--no-image", action="store_true", help="don't stream the camera image")
    ap.add_argument("--video", help="replay a recorded video file instead of the webcam")
    ap.add_argument("--recording", metavar="DIR", help="play a tools/record_spin.py recording (colour + depth) "
                    "back as if it were the RealSense")
    ap.add_argument("--no-gestures", action="store_true", help="don't send swipe / select events (a recording's "
                    "arm movements would change the garment being looked at)")
    ap.add_argument("--no-shape", action="store_true", help="don't measure the body's build from depth (garments "
                    "are then cut for an average build)")
    ap.add_argument("--frames", metavar="A:B", help="with --recording: only these frame indices, looped")
    ap.add_argument("--calib-dist", type=float, help="stand exactly this many metres from the camera; "
                    "calibrates the distance estimate and exits")
    ap.add_argument("--log", action="store_true", help="print tracking state every second")
    ap.add_argument("--measure-tilt", action="store_true", help="depth camera: print how far the camera is pitched "
                    "down every 2 s, from the floor, ceiling and walls in view (camtilt.py)")
    ap.add_argument("--latency-log", metavar="CSV", help="latency test: write each frame's per-stage times "
                    "(exposure, arrival, pose done, joints ready, sent) to this CSV")
    ap.add_argument("--ep-log", action="store_true", help="ONNX Runtime info logging: shows how many nodes of "
                    "each model Core ML / TensorRT took and what fell back to the CPU")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = json.load(open(args.config))
    cc, comp = cfg["camera"], cfg.get("compute", {})

    backend = Backend({**comp, "verbose": args.ep_log})
    pose = CloseUp(BlazePose(backend))
    hand_model = HandPose(backend)
    t_w = time.time()                                # compile Core ML programs / TensorRT engines now
    warmup(pose.pose.det, (1, DET_SIZE, DET_SIZE, 3))
    warmup(pose.pose.lm, (1, LM_SIZE, LM_SIZE, 3))
    warmup(hand_model.model, (1, HAND_SIZE, HAND_SIZE, 3))
    hands = HandWorker(hand_model)
    cam, depth, sensor = open_source(args, cfg, backend)
    print(backend.summary())
    print(f"[backend] devices {backend.devices}, CPU threads {backend.threads}, depth "
          f"{'RealSense' if sensor else 'model capped at %s Hz' % comp.get('depth_max_hz', 12.0)}, "
          f"warm-up {time.time() - t_w:.1f} s")

    frame, _, seq = cam.read(0)
    H, W = frame.shape[:2]
    K = Intrinsics(**cam.intrinsics) if sensor else Intrinsics.load(cc, W, H)
    cal = {"skel": (1.0, 0.0), "da": (1.0, 0.0), "points": [], "calibrated": True} if sensor else load_depth_calib()
    src = "factory calibration" if sensor else \
        "intrinsics.json" if os.path.exists(cc.get("intrinsics_file", "")) else f"hfov {cc['hfov_deg']} deg guess"
    print(f"[cam] {W}x{H}  fx={K.fx:.0f} ({src})  depth calib: skel={cal['skel']} da={cal['da']} "
          f"from {[p['d'] for p in cal['points']]} m")
    net = Streamer(cfg["net"]["host"], cfg["net"]["port"], cfg["net"]["image_width"],
                   args.latency_log, cfg["net"].get("mirror_port", 0))
    # (its own copy of the model: the fists' runs on another thread)
    tracker = Tracker(cfg, args, K, W, H, depth, sensor, hands, cal, HandTracker(HandPose(backend), wait_s=0.012))
    gest = tracker.gest
    # exposure -> frame delivered to us (RealSense frames already carry their exposure time)
    cam_lat = (cc.get("realsense", {}) if sensor else cc).get("latency_s", 0.0)
    mask_w = cfg["net"].get("mask_width", 256)
    idle_fps = comp.get("idle_pose_fps", 6.0)

    fps, pose_ms, t_log, t_snap, t_tilt, last_run, last_dbg = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ""
    stalled = False
    while True:
        last_seq = seq
        frame, stamp, seq = cam.read(seq)
        if seq == last_seq:                          # no new frame in a second: the old one is not a person
            if not stalled:
                print("[cam] no new frames: showing nobody until it is back", flush=True)
                stalled = True
            tracker.lost(time.time())
            net.push(tracker.message(time.time(), seq))
            continue
        stalled = False
        # nobody in view for a while: only look for a person a few times a second
        if stamp - tracker.last_seen > IDLE_S and stamp - last_run < 1.0 / idle_fps:
            continue
        last_run = stamp
        t0 = time.time()
        t_arrive = cam.read_recv                      # when this frame reached this machine
        t_cap = stamp - cam_lat
        depth.submit(frame)
        res = pose(frame, stamp, cam.depth * np.float32(cam.depth_scale) if sensor and pose.close and cam.depth is not None else None)
        t_pose = time.time()
        pose_ms = 0.9 * pose_ms + 0.1 * (t_pose - t0) * 1000
        msg = tracker.message(t_cap, seq)
        tracker.update(msg, frame, stamp, res)
        depth.active = stamp - tracker.last_seen < IDLE_S

        fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-3)
        msg["proc_fps"], msg["depth_hz"] = round(fps, 1), round(depth.hz, 1)
        # per-stage host times for the latency test (Unreal logs its own stages against these)
        msg["lat"] = {"exposure": round(stamp, 6), "arrive": round(t_arrive, 6), "pose": round(t_pose, 6),
                      "joints": round(time.time(), 6)}
        mask = None
        if msg["tracked"] and mask_w:
            m = frame_mask(res, W, H, mask_w)
            labelled = tracker.parts(stamp, frame, m, res["uv"], res["vis"], tracker.found_hands)
            if labelled is not None and "grown" in res:      # a pose carried along, the head out of the picture: no hair in it
                labelled[labelled == OTHER] = EDGE
            msg["parts"] = labelled is not None      # whether the mask says which pixels are skin and which clothes
            mask = (t_cap, m if labelled is None else labelled)
        net.push(msg, None if args.no_image else (t_cap, frame), mask)

        if msg["events"]:
            print(f"[gesture] {msg['events']}   {gest.debug}")
        elif args.log and gest.debug and gest.debug != last_dbg:
            print(f"[swipe?] {gest.debug}")
        last_dbg = gest.debug
        if args.log and stamp - t_log > 1.0:
            t_log = stamp
            print(f"[state] tracked={msg['tracked']} range={msg['range']} dist={msg['dist']:.2f} "
                  f"zskel={msg.get('z_skel')} zda={msg.get('z_da')} scale={msg.get('scale')} "
                  f"fists={tracker.fists} prog={msg['fist_progress']} pose={pose_ms:.1f}ms hands={hands.ms:.1f}ms "
                  f"proc={fps:.0f}fps depth={depth.hz:.0f}Hz "
                  f"{f'cam={cam.color_hz:.0f}fps ' if sensor else ''}"
                  f"net={'up' if net.connected else 'down'}")
        if args.measure_tilt and sensor and stamp - t_tilt > 2.0 and cam.depth is not None:
            t_tilt = stamp
            print(camtilt.report(cam.depth, cam.depth_scale, K), flush=True)
        if args.snapshot and stamp - t_snap > 1.0:
            t_snap = stamp
            write_snapshot(args.snapshot, frame, res, msg, tracker.fists)


if __name__ == "__main__":
    # a background job starts with SIGINT ignored, so asked to stop that way it ran on, holding the
    # camera; both signals now exit the normal way, which also stops the camera (realsense.py, atexit)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main()
