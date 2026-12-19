"""routine.py's robot interface on a Microduck, through its runtime: robotd and mediad (pollen-robotics/microduck,
API 77). It runs where their sockets are: on a laptop, with them forwarded over ssh (README), or on the robot.

From the runtime it uses:
  robot.subscribe   the state, 50 times a second: IMU, odometry, joint velocities, battery, the camera's pose on the trunk
  robot.move        the walk's twist, sent every step (the runtime stops the walk 0.5 s after the last one)
  robot.do          sit_toggle (sit down, stand up), and the two scoot policies as seated skills: one 0.5 s run at a time,
                    each with its own twist (the skills' command ranges are set when they are added: microdock.py setup)
  media.frame       the head camera's picture, in which it finds the dock's AprilTag

The pose in the dock's frame (routine.py's tag()) is the last tag sighting carried on by the runtime's odometry; the
heading (yaw()) is the IMU's, offset to the dock's frame at each sighting, so it holds while the duck faces away.
"""
import collections, json, math, os, socket, threading, time
import numpy as np

API_VERSION = 77                 # duck-ipc-proto at pollen-robotics/microduck 0a42f5e

# The dock's tag: AprilTag tag36h11 #0 (microdock/source/cad.py). Its 10 x 10 cells span 56 mm, so the black square
# is 8 cells, 44.8 mm. On the v3 egg its centre is 205 mm up (strapswing.EGG_TAG_CZ), on the board's face (x = 0), raised
# 0.6 mm. The printed pattern is OpenCV's tag36h11 #0 turned 180 degrees (checked against cv2.aruco), so OpenCV's
# marker frame (x right, y up, z out of the tag, as OpenCV draws #0) has x along the dock's -y and y along its -z.
TAG_ID = 0
TAG_SIZE = 0.0448
TAG_POS = (0.0006, 0.0, 0.205)
R_DOCK_MARKER = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

# The head camera's calibrations, as robotd_params::CameraIntrinsics has them (pollen-robotics/microduck 0a42f5e):
# measured on the 1280 x 720 frame, scaled to the frame's size. width, height, fx, fy, cx, cy, k1 k2 p1 p2 k3.
CAMERAS = {
    "beta": (1280, 720, 695.6216231288809, 696.0209167299262, 627.4740538073111, 363.60566030048255,
             [-0.368607360841971, 0.13550162561831905, 0.00012682873881955374, 0.0008719998338708391, -0.022368269599378002]),
    "alpha": (1280, 720, 1061.8060025020175, 1062.193713957031, 596.7776848217006, 474.52348043048636,
              [-0.34695388691888, 0.14615866153945595, -0.0007449157712424215, -0.0022167170528743837, -0.016437266141048814]),
}


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def quat_matrix(q):
    """[w, x, y, z] -> 3 x 3 rotation."""
    w, x, y, z = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def quat_yaw(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


class RpcError(RuntimeError):
    pass


class Rpc:
    """One NDJSON JSON-RPC 2.0 connection to a runtime daemon's unix socket, after its hello."""

    def __init__(self, path, client="microdock", timeout=5.0):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout); self.sock.connect(path)
        self.rf = self.sock.makefile("rb"); self.next_id = 0; self.lock = threading.Lock()
        self.hello = self.call("hello", {"api_version": API_VERSION, "client": client})

    def _send(self, msg):
        self.sock.sendall((json.dumps(msg, separators=(",", ":")) + "\n").encode())

    def notify(self, method, params=None):
        with self.lock:
            self._send({"jsonrpc": "2.0", "method": method, **({} if params is None else {"params": params})})

    def call(self, method, params=None):
        with self.lock:
            self.next_id += 1; i = self.next_id
            self._send({"jsonrpc": "2.0", "id": i, "method": method, **({} if params is None else {"params": params})})
            while True:
                line = self.rf.readline()
                if not line: raise ConnectionError(f"{method}: the daemon hung up")
                m = json.loads(line)
                if m.get("id") != i: continue                 # a notification, or an answer to something older
                if m.get("error"): raise RpcError(f"{method}: {m['error'].get('message', m['error'])}")
                return m.get("result")

    def close(self):
        try: self.sock.close()
        except OSError: pass


class StateStream(threading.Thread):
    """robot.subscribe on a connection of its own: the latest state, and the last few seconds of them, each with the
    time it arrived (this machine's clock)."""

    def __init__(self, path, hz=50):
        super().__init__(daemon=True)
        self.rpc = Rpc(path, client="microdock-state")
        r = self.rpc.call("robot.subscribe", {"hz": hz}) or {}
        if r.get("accepted") is False: raise RpcError(f"robot.subscribe refused: {r.get('unavailable', r)}")
        self.subscribed = r; self.cv = threading.Condition(); self.latest = None; self.n = 0
        self.history = collections.deque(maxlen=400); self.error = None; self.stopped = False

    def run(self):
        try:
            while not self.stopped:
                line = self.rpc.rf.readline()
                if not line: raise ConnectionError("robotd hung up the state stream")
                m = json.loads(line)
                if m.get("method") != "robot.state": continue
                tc = time.time()
                with self.cv:
                    self.latest = m["params"]; self.history.append((tc, m["params"])); self.n += 1; self.cv.notify_all()
        except Exception as e:                                # noqa: BLE001 (handed to the control loop)
            self.error = e
            with self.cv: self.cv.notify_all()

    def wait_next(self, n0, timeout=0.25):
        with self.cv:
            self.cv.wait_for(lambda: self.n > n0 or self.error is not None, timeout)
        if self.error: raise self.error
        return self.n

    def at(self, tc):
        """The state that arrived closest to time tc."""
        with self.cv: h = list(self.history)
        return min(h, key=lambda e: abs(e[0] - tc))[1] if h else None

    def stop(self):
        self.stopped = True; self.rpc.close()


def fetch_frame(path):
    """One frame off mediad's media.frame: (header, bytes). mediad answers one request per connection."""
    r = Rpc(path, client="microdock-camera")
    try:
        with r.lock:
            r.next_id += 1
            r._send({"jsonrpc": "2.0", "id": r.next_id, "method": "media.frame"})
            m = json.loads(r.rf.readline())
            if m.get("error"): raise RpcError(f"media.frame: {m['error'].get('message')}")
            h = m["result"]; data = r.rf.read(h["bytes"])
            if len(data) != h["bytes"]: raise ConnectionError("media.frame: a short frame")
            return h, data
    finally:
        r.close()


class TagFinder:
    """The dock's tag in a frame, and the trunk's pose in the dock's frame from it."""

    def __init__(self, camera="beta"):
        import cv2
        self.cv2 = cv2; self.camera = camera
        params = cv2.aruco.DetectorParameters(); params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
        s = TAG_SIZE/2
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)   # OpenCV's corner order
        self.T_dock_marker = pose(R_DOCK_MARKER, TAG_POS)

    def intrinsics(self, w, h):
        w0, h0, fx, fy, cx, cy, dist = CAMERAS[self.camera]
        if abs(w/h - w0/h0) > 1e-3: raise ValueError(f"a {w} x {h} frame is not the calibration's {w0} x {h0}, scaled")
        k = w/w0
        return np.array([[fx*k, 0, cx*k], [0, fy*k, cy*k], [0, 0, 1.0]]), np.array(dist)

    @staticmethod
    def gray(header, data):
        w, h = header["width"], header["height"]
        g = np.frombuffer(data, np.uint8).reshape(h, w*2)[:, 1::2]           # UYVY: every second byte is Y
        rot = header.get("rotate", 0)
        if rot: raise ValueError(f"a camera mounted at {rot} degrees: not handled")
        return np.ascontiguousarray(g)

    def find(self, header, data, T_trunk_cam):
        """The tag in a frame: dict(T: the trunk's pose in the dock's frame, 4 x 4, from the tag alone; t_cam: the tag's
        centre in the camera's frame, m), or None. T_trunk_cam: the camera's pose on the trunk (the state's frames.camera,
        OpenCV's camera axes) when the frame was taken.

        A 45 mm tag seen nearly head-on gives its place well and its turn badly: a third of a pixel at the corners turns
        it by degrees at 40 cm (fake_runtime: 1 degree, 8 mm sideways at 40 cm; 1.7 degrees, 17 mm at 60 cm; nothing at
        22 cm). So MicroduckRobot takes the heading from the IMU, offset by the sightings (the close ones most), and the
        place from where the tag is in the picture."""
        cv2 = self.cv2; g = self.gray(header, data)
        corners, ids, _ = self.det.detectMarkers(g)
        if ids is None: return None
        hit = [c for c, i in zip(corners, ids.ravel()) if i == TAG_ID]
        if not hit: return None
        K, dist = self.intrinsics(header["width"], header["height"])
        ok, rvec, tvec = cv2.solvePnP(self.obj, hit[0].reshape(4, 2).astype(np.float64), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok: return None
        T_cam_marker = pose(cv2.Rodrigues(rvec)[0], tvec.ravel())
        return dict(T=self.T_dock_marker @ np.linalg.inv(T_cam_marker) @ np.linalg.inv(T_trunk_cam), t_cam=tvec.ravel().copy())


class MicroduckRobot:
    """routine.py's robot on the runtime. step() keeps time with the robot's 50 Hz state."""

    SKILLS = dict(dock="scoot_dock", undock="scoot_undock")
    WINDOW_S = 0.5                       # each scoot skill's run (its --hold)
    RANGE = ((-0.1, 0.0, -0.3), (0.1, 0.0, 0.3))      # the twist the scoot skills take (their --command-min/max)

    def __init__(self, robotd="/run/robotd.sock", media="/run/mediad/media.sock", camera="auto", log=None,
                 rise_v=0.08, skills=None, frame_hz=10.0):
        self.rpc = Rpc(robotd)
        self.stream = StateStream(robotd); self.stream.start()
        self.stream.wait_next(0, timeout=3.0)
        if self.stream.latest is None: raise RpcError("no state from robotd")
        if camera == "auto":
            try: asset = (self.rpc.call("robot.model") or {}).get("asset", "")
            except RpcError: asset = ""
            camera = "alpha" if "alpha" in asset else "beta"
        self.camera = camera; self.finder = TagFinder(camera) if media else None
        self.media = media; self.frame_hz = frame_hz
        self.skills = dict(self.SKILLS, **(skills or {}))
        self.mode = None; self.vel = (0.0, 0.0, 0.0); self.k = 0; self.n = self.stream.n
        self.run = None                  # the skill run in flight: dict(t, twist, seen)
        self.fix = None; self.fixes = 0; self.yaw_off = None; self.lock = threading.Lock()
        self.rise_v = rise_v; self.v_base = None; self.v_hist = collections.deque(maxlen=150)
        self.marks = {}; self.rest = False; self.logf = open(log, "a") if log else None; self.stopped = False
        self.log_lock = threading.Lock()
        if media:
            self.cam = threading.Thread(target=self._camera_loop, daemon=True); self.cam.start()

    # -- the camera
    def _camera_loop(self):
        period = 1.0/self.frame_hz
        while not self.stopped:
            t0 = time.time()
            try:
                header, data = fetch_frame(self.media); t_rx = time.time()
                tc = header.get("captured_at_unix_us", 0)/1e6
                if not (t_rx - 2.0 < tc <= t_rx + 0.05): tc = t_rx - 0.1     # clocks apart: about the usual delay
                s = self.stream.at(tc)
                cam = (s or {}).get("frames", {}).get("camera")
                if cam:
                    T_trunk_cam = pose(quat_matrix(cam["quat"]), cam["pos"])
                    sol = self.finder.find(header, data, T_trunk_cam)
                    if sol is not None: self._sighting(sol, T_trunk_cam, tc, s)
            except Exception as e:                            # noqa: BLE001 (the camera is retried; the log says why)
                self._log(dict(event="camera_error", error=str(e)))
                time.sleep(0.5)
            time.sleep(max(0.0, period - (time.time() - t0)))

    def _sighting(self, sol, T_trunk_cam, tc, s):
        T = sol["T"]; x, y, z = T[0, 3]*1000, T[1, 3]*1000, T[2, 3]*1000; yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        if not (40 < z < 300) or not s.get("imu"): return     # not the trunk's height: a bad solve
        odom = s.get("odom") or {}; q = s["imu"]["quat"]; d = float(np.linalg.norm(sol["t_cam"]))
        w = 1.0/(1.0 + (d/0.3)**4)                            # how far to trust its turn: 0.94 at 15 cm, 0.5 at 30, 0.06 at 60
        with self.lock:
            off = wrap(yaw - quat_yaw(q))
            self.yaw_off = off if self.yaw_off is None else wrap(self.yaw_off + 0.5*w*wrap(off - self.yaw_off))
            self.fix = dict(t=tc, t_cam=sol["t_cam"], T_trunk_cam=T_trunk_cam, q=list(q), d=d,
                            odom=(list(odom.get("position", [0, 0, 0])), odom.get("yaw", 0.0)))
            self.fixes += 1
        self._log(dict(event="tag", x=round(x, 1), y=round(y, 1), yaw=round(yaw, 2), z=round(z, 1), d=round(d*1000),
                       off=round(self.yaw_off, 2), age=round(time.time() - tc, 3)))

    def wait_for_tag(self, timeout=10.0):
        t0 = time.time()
        while self.fixes == 0 and time.time() - t0 < timeout:
            self.step("look")
        return self.fixes > 0

    # -- the interface
    def command(self, vx=0.0, vy=0.0, wz=0.0, head=None):
        self.vel = (float(vx), float(vy), float(wz))          # head: the scoot skills run with it zeroed, the walk at zero

    def step(self, phase):
        if self.mode == "walk":
            vx, vy, wz = self.vel
            self.rpc.notify("robot.move", {"vx": vx, "vy": vy, "vyaw": wz})
        elif self.mode in ("dock", "undock"):
            self._skill_tick()
        self.n = self.stream.wait_next(self.n); self.k += 1
        s = self.stream.latest; b = s.get("battery") or {}
        if b.get("volts"): self.v_hist.append(b["volts"])
        if self.k % 5 == 0 or phase != getattr(self, "_phase", None):
            try: est = self.estimate()
            except RuntimeError: est = None
            self._log(dict(event="step", k=self.k, phase=phase, mode=self.mode, cmd=[round(v, 3) for v in self.vel],
                           policy=s.get("policy"), volts=b.get("volts"), pose=None if est is None else [round(v, 1) for v in est]))
        self._phase = phase

    def _skill_tick(self):
        """One run of the scoot skill at a time, each on the twist commanded when it starts. The runtime refuses a new
        twist mid-run, and between runs the sit/stand holds the seat for at least a tick."""
        name = self.skills[self.mode]; s = self.stream.latest; now = time.time()
        if self.run is not None:
            if s.get("policy") == name: self.run["seen"] = True
            done = self.run["seen"] and s.get("policy") != name
            lost = not self.run["seen"] and now - self.run["t"] > 0.3                  # accepted but never ran
            if not (done or lost or now - self.run["t"] > self.WINDOW_S + 0.5): return
            self.run = None
        lo, hi = self.RANGE
        tw = [min(max(v, a), b) for v, a, b in zip(self.vel, lo, hi)]
        r = self.rpc.call("robot.do", {"skill": name, "command": tw}) or {}
        if r.get("accepted"): self.run = dict(t=now, twist=tw, seen=False)
        else: self._log(dict(event="skill_refused", skill=name, reason=r.get("reason")))

    def use(self, name):
        self._log(dict(event="use", name=name))
        if name == "walk":
            self.mode = "walk"
            self.rpc.notify("robot.head", {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0})
        elif name in ("sit", "stand"):
            self._end_skill(); self.mode = None
            for _ in range(25):                               # refused while the seat settles or a run ends: retry
                r = self.rpc.call("robot.do", {"skill": "sit_toggle"}) or {}
                if r.get("accepted"): break
                self._log(dict(event="sit_toggle_refused", reason=r.get("reason"))); self.n = self.stream.wait_next(self.n)
            else:
                raise RpcError(f"sit_toggle ({name}) refused: {r.get('reason')}")
        elif name == "seat":
            self._end_skill(); self.mode = None                   # no skill: the runtime's sitstand holds the seat
        elif name in ("dock", "undock"):
            self.mode = name; self.run = None
            if name == "dock": self.v_base = float(np.median(list(self.v_hist)[-100:])) if self.v_hist else None
        else:
            raise ValueError(name)

    def _end_skill(self):
        """Wait out the scoot skill's run in flight, if any (a sit_toggle is refused while one runs)."""
        if self.mode in ("dock", "undock") and self.run is not None:
            name = self.skills[self.mode]; t0 = time.time()
            while time.time() - t0 < self.WINDOW_S + 0.5 and self.stream.latest.get("policy") == name:
                self.n = self.stream.wait_next(self.n)
        self.run = None

    def estimate(self):
        """(x mm, y mm, yaw deg) in the dock's frame: the last sighting carried on by the odometry, or None."""
        with self.lock: f, off = self.fix, self.yaw_off
        if f is None: return None
        # the trunk when the frame was taken: its heading the IMU's plus the offset, its tilt the IMU's; its place such
        # that the tag's centre is where the camera saw it
        qy = quat_yaw(f["q"]); th = math.radians(qy + off)
        R_dock_trunk = rot_z(th) @ rot_z(-math.radians(qy)) @ quat_matrix(f["q"])
        v = f["T_trunk_cam"][:3, :3] @ f["t_cam"] + f["T_trunk_cam"][:3, 3]
        p_f = np.array(TAG_POS) - R_dock_trunk @ v
        # then on by the odometry, turned from its frame into the dock's
        s = self.stream.latest; o = s.get("odom") or {}
        p, (p0, oy0) = o.get("position", [0, 0, 0]), f["odom"]
        a = th - oy0                                          # the odometry's frame to the dock's (its yaw is the IMU's)
        dx, dy = p[0] - p0[0], p[1] - p0[1]
        x = 1000*(p_f[0] + math.cos(a)*dx - math.sin(a)*dy); y = 1000*(p_f[1] + math.sin(a)*dx + math.cos(a)*dy)
        return (x, y, self.yaw())

    def tag(self):
        e = self.estimate()
        if e is None: raise RuntimeError("the dock's tag has not been seen")
        return e

    def yaw(self):
        s = self.stream.latest
        if self.yaw_off is None or not s.get("imu"): raise RuntimeError("no heading: the tag has not been seen")
        return wrap(quat_yaw(s["imu"]["quat"]) + self.yaw_off)

    def still(self):
        s = self.stream.latest; v = s.get("velocities") or [0.0]; g = (s.get("imu") or {}).get("gyro", [0, 0, 0])
        return max(abs(x) for x in v) < 0.1 and math.sqrt(sum(x*x for x in g)) < 0.05

    def connected(self):
        """The battery's voltage risen by rise_v over its level before backing in, for the last second: charging. The
        robot can't sense USB power itself (README); the threshold is to be measured on the robot."""
        if self.v_base is None or len(self.v_hist) < 50: return False
        return min(list(self.v_hist)[-50:]) > self.v_base + self.rise_v

    def backed_past(self):
        return False

    def resting(self, flag):
        self.rest = flag; self._log(dict(event="resting", flag=flag))

    def released(self, mm):
        return False                                            # no signal: the open-loop schedule runs to its end

    def scooted_out(self, mm):
        return False

    def mark(self, name):
        try: e = self.estimate()
        except RuntimeError: e = None
        self.marks[name] = e; self._log(dict(event="mark", name=name, pose=e and [round(v, 1) for v in e]))

    # -- the rest
    def _log(self, d):
        if self.logf:
            d["t"] = round(time.time(), 3)
            with self.log_lock: self.logf.write(json.dumps(d) + "\n"); self.logf.flush()

    def battery(self):
        return (self.stream.latest or {}).get("battery") or {}

    def close(self):
        self.stopped = True
        try:
            if self.mode == "walk": self.rpc.notify("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
        except OSError: pass
        self.stream.stop(); self.rpc.close()
        if self.logf: self.logf.close()
