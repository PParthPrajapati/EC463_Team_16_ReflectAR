"""Camera-free tests of what happens when a camera, a message or a model misbehaves."""
import os, socket, sys, time, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from transport import Streamer


class Faults(unittest.TestCase):
    """What happens at the mirror when a camera or a message misbehaves."""

    class Cap:                                         # a webcam: slow to start, then unplugged once
        opened = 0

        def __init__(self, *a):
            type(self).opened += 1
            self.t, self.left = time.time(), 3 if self.opened == 1 else 10 ** 9

        def set(self, *a): pass
        def release(self): pass
        def isOpened(self): return True

        def read(self):
            time.sleep(0.01)
            if time.time() - self.t < 1.2 or self.left <= 0:
                return False, None
            self.left -= 1
            return True, np.zeros((4, 4, 3), np.uint8)

    def test_webcam_waits_for_its_first_frame_and_is_reopened(self):
        import webcam
        real, webcam.cv2.VideoCapture = webcam.cv2.VideoCapture, self.Cap
        reopen, webcam.Camera.REOPEN_S = webcam.Camera.REOPEN_S, 1.5
        try:
            cam = webcam.Camera(0, 4, 4)
            frame, _, seq = cam.read(0)
            self.assertIsNotNone(frame)
            t0 = time.time()
            while seq < 6 and time.time() - t0 < 10:
                seq = cam.read(seq)[2]
            self.assertGreaterEqual(seq, 6)
            self.assertEqual(self.Cap.opened, 2)
        finally:
            webcam.cv2.VideoCapture, webcam.Camera.REOPEN_S = real, reopen

    def test_an_unwritable_message_does_not_end_the_link(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        net = Streamer("127.0.0.1", port)
        with socket.create_connection(("127.0.0.1", port)) as c:
            c.settimeout(3)
            time.sleep(0.2)
            for value in (np.float32(1), float("nan")):
                net.push({"events": [], "v": value})
                time.sleep(0.1)
            net.push({"events": [], "v": 7})
            self.assertIn(b'"v":7', c.recv(4096))

    def test_a_lowered_hand_leaves_no_fist_and_errors_do_not_end_the_worker(self):
        import server
        calls = []

        def hands(rgb, roi):
            calls.append(roi)
            time.sleep(0.05)
            if roi == "bad":
                raise ValueError("degenerate")
        real, server.is_fist = server.is_fist, lambda r: True
        try:
            w, im = server.HandWorker(hands), np.zeros((4, 4, 3), np.uint8)
            w.submit(im, {"left": "ok"})
            time.sleep(0.02)
            w.submit(im, {})                           # lowered while the classifier is busy
            time.sleep(0.1)
            self.assertEqual(w.submit(im, {"left": "bad"}), {})
            time.sleep(0.1)
            w.submit(im, {"left": "ok"})
            time.sleep(0.1)
            self.assertEqual(w.submit(im, {"left": "ok"}), {"left": True})
        finally:
            server.is_fist = real


if __name__ == "__main__":
    unittest.main()
