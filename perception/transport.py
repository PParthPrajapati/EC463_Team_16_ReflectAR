"""TCP link to the renderers.

Wire format (TCP, Python is the server, the renderer connects):
    1 byte type ('J' = JSON tracking frame, 'R' = raw camera image, 'M' = person mask)
    4 byte big-endian payload length
    payload: 'J' = UTF-8 JSON; 'R' = 8-byte big-endian float64 capture time + uint16 width +
                   uint16 height + RGB24 pixels (rows bottom first, ready for a texture upload). Raw over localhost costs far
                   less CPU than a JPEG encode here plus a decode in the renderer;
             'M' = float64 capture time + uint16 width + uint16 height + person mask
                   (uint8, rows top first, 255 = person; in frames with "parts", above 127 = person:
                   255 skin, 235 skin that is no hand's, 200 hair and trousers, 165 undecided, 150 the shirt they came in; see parts.py)
"""
import json, socket, struct, threading, time
import cv2


class Streamer:
    """TCP server for the renderers. Keeps only the newest image; JSON events are merged.

    Two renderers can run off one camera: the view on the camera image (port) and the mirror
    output (mirror_port), which draws the garments alone and is not sent the camera images. A new
    connection on a port replaces the one that was there.

    Tracking JSON goes out first; the image is prepared afterwards on this thread, so neither
    that nor the larger write delays the pose.
    """

    def __init__(self, host, port, image_width=960, latency_log=None, mirror_port=0):
        self.image_w = image_width                   # width the camera image is sent at
        # latency test: one CSV row per sent frame with its per-stage host times (s, time.time())
        self.lat_log = None
        if latency_log:
            self.lat_log = open(latency_log, "w", buffering=1)
            self.lat_log.write("seq,tracked,t_exposure,t_arrive,t_pose,t_joints,t_send\n")
            print(f"[latency] logging per-stage times to {latency_log}")
        self.conns = {}                              # port -> connection
        self.lock = threading.Condition()
        self.json_msg = None
        self.image = None                            # (capture time, BGR frame)
        self.mask = None                             # (capture time, uint8 mask)
        for prt, images in ((port, True), (mirror_port, False)):
            if not prt:
                continue
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, prt))
            srv.listen(1)
            threading.Thread(target=self._accept, args=(srv, prt, images), daemon=True).start()
            print(f"[net] listening on {host}:{prt}" + ("" if images else " (mirror output: no camera images)"))
        threading.Thread(target=self._send, daemon=True).start()

    @property
    def connected(self):
        return bool(self.conns)

    def _accept(self, srv, port, images):
        while True:
            c, addr = srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            c.settimeout(1.0)                        # a stalled renderer must not hold up the other one
            print(f"[net] renderer connected from {addr} on :{port}")
            with self.lock:
                if port in self.conns:
                    self.conns[port][0].close()
                self.conns[port] = (c, images)

    def push(self, msg, image=None, mask=None):
        with self.lock:
            if not self.conns:
                msg["events"] = []                   # nobody to act on them: don't replay later
            elif self.json_msg is not None:          # unsent: keep its events
                msg["events"] = self.json_msg["events"] + msg["events"]
            self.json_msg = msg
            if image is not None:
                self.image = image
            if mask is not None:
                self.mask = mask
            self.lock.notify()

    def _send(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.json_msg is not None and self.conns)
                msg, img, mask, conns = self.json_msg, self.image, self.mask, dict(self.conns)
                self.json_msg, self.image, self.mask = None, None, None
            msg["t_send"] = time.time()
            try:                                     # one bad value must not end this thread, and the show
                body = json.dumps(msg, separators=(",", ":"), allow_nan=False).encode()
            except (TypeError, ValueError) as e:
                print(f"[net] frame {msg.get('seq')} not sent: {e}", flush=True)
                continue
            packets = [b"J" + struct.pack(">I", len(body)) + body]
            if mask is not None:
                t_m, m = mask
                packets.append(b"M" + struct.pack(">IdHH", m.size + 12, t_m, m.shape[1], m.shape[0]) + m.tobytes())
            rgb = None
            for port, (conn, images) in conns.items():
                try:
                    for pk in packets:
                        conn.sendall(pk)
                    if img is not None and images:
                        if rgb is None:
                            t_img, frame = img
                            h, w = frame.shape[:2]
                            fw, fh = self.image_w, int(h * self.image_w / w)
                            small = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA)
                            rgb = cv2.cvtColor(cv2.flip(small, 0), cv2.COLOR_BGR2RGB).tobytes()   # bottom row first
                            rgb = b"R" + struct.pack(">IdHH", len(rgb) + 12, t_img, fw, fh) + rgb
                        conn.sendall(rgb)
                except OSError:
                    print(f"[net] renderer on :{port} disconnected")
                    with self.lock:
                        if self.conns.get(port, (None,))[0] is conn:
                            del self.conns[port]
                    conn.close()
            if self.lat_log and "lat" in msg:
                L = msg["lat"]
                self.lat_log.write(f"{msg['seq']},{int(msg['tracked'])},{L['exposure']:.6f},{L['arrive']:.6f},"
                                   f"{L['pose']:.6f},{L['joints']:.6f},{msg['t_send']:.6f}\n")
