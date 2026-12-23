"""Webcam (or video file) capture on its own thread; realsense.py is the depth-camera counterpart."""
import sys, threading, time
import cv2


class Camera:
    """Grabs frames on a thread so inference never waits on the driver."""

    APIS = {"avfoundation": cv2.CAP_AVFOUNDATION, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW,
            "v4l2": cv2.CAP_V4L2, "any": cv2.CAP_ANY}

    def __init__(self, index, w, h, video=None, api="auto"):
        self.video = video
        if api == "auto":
            api = {"darwin": "avfoundation", "win32": "msmf"}.get(sys.platform, "any")
        self.cap = cv2.VideoCapture(video) if video else cv2.VideoCapture(index, self.APIS[api])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera. macOS: grant camera access to your terminal app "
                               "(System Settings > Privacy & Security > Camera). Windows: Settings > Privacy > "
                               "Camera, and close other apps using it; or try \"api\": \"dshow\" in config.json.")
        self.frame, self.stamp, self.seq = None, 0.0, 0
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            if not ok:
                if self.video:                       # loop recordings
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.01)
                continue
            if self.video:
                time.sleep(1 / 30)
            with self.cond:
                self.frame, self.stamp, self.seq = f, time.time(), self.seq + 1
                self.cond.notify_all()

    def read(self, last_seq):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=1.0)
            self.read_recv = self.stamp                  # a webcam frame's stamp is its arrival time
            return self.frame, self.stamp, self.seq
