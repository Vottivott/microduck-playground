"""A stand-in for Microduck's runtime, to run microdock.py without a robot: robotd's and mediad's sockets, answering the
calls microduck_robot.py makes as the runtime answers them (pollen-robotics/microduck 0a42f5e), on a duck that moves as
commanded in a room with the dock. Its camera draws the dock's tag as printed (cad.tag_cells), through the beta camera's
calibration and lens distortion. It checks the client, not the physics: the walk, the sit and the scoot are kinematic.

  python fake_runtime.py --dir /tmp/fakeduck --start 450,10,180     (x mm, y mm, yaw deg in the dock's frame)

serves /tmp/fakeduck/robotd.sock and /tmp/fakeduck/media.sock, and writes the true track to /tmp/fakeduck/track.jsonl.
"""
import argparse, json, math, os, socket, threading, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
import microduck_robot as mr

TAG36H11_ID0 = 0xd5d628584                  # as microdock/source/cad.py prints it


def tag_cells(code=TAG36H11_ID0):
    """cad.tag_cells: 10 x 10, True = white; row 0 at the top, column 0 on the left as seen from the room."""
    g = np.ones((10, 10), bool); g[1:9, 1:9] = False
    for i in range(36):
        r, c = divmod(i, 6); g[2 + r, 2 + c] = bool((code >> (35 - i)) & 1)
    return g


class Duck:
    """The duck, kinematic, in the dock's frame (m, rad): walking, sitting, seated (scooting in skill runs), rising."""
    DRIFT = {1: (-0.004, -0.009), -1: (0.012, 0.022)}   # the turn's drift in the body frame, m per rad turned (ccw, cw)
    X_DOCK = 0.075                                      # the trunk's x when the tip is on the adapter
    CAPTURE = (0.022, 9.0)                              # the hood guides the tip in from this far off (m) and turned (deg)

    def __init__(self, x, y, yaw, seed=0):
        self.rng = np.random.default_rng(seed)
        self.x, self.y, self.yaw = x, y, yaw; self.v = np.zeros(3); self.state = "standing"; self.t_state = 0.0
        self.move = (0.0, 0.0, 0.0, -1.0); self.run = None; self.queued = None; self.docked = False; self.pull = 0.0
        self.boot_yaw = self.rng.uniform(-math.pi, math.pi); self.odom = np.zeros(2); self.odom_scale = 0.95
        self.volts = 7.60; self.charge = 0.0; self.t = 0.0; self.lock = threading.Lock(); self.events = []

    def z(self):
        return 0.155 if self.state in ("standing",) else 0.09

    def policy(self):
        if self.run: return self.run["name"]
        if self.state == "standing": return "walk" if np.linalg.norm(self.v) > 0.05 else "stand"
        return "sitstand"

    def tick(self, dt=0.02):
        with self.lock:
            self.t += dt; self.t_state += dt
            if self.queued and self.run is None and self.state == "seated":
                self.run = dict(self.queued, left=0.5); self.queued = None
            body = np.zeros(3)
            if self.state == "standing":
                vx, vy, wz, t0 = self.move
                cmd = np.array([vx, vy, wz]) if self.t - t0 < 0.5 else np.zeros(3)
                if np.linalg.norm(cmd) <= 0.05: cmd = np.zeros(3)              # the standing threshold
                self.v += (cmd*np.array([0.9, 0.9, 0.8]) - self.v)*min(1.0, dt/0.25)
                body = self.v.copy()
                if abs(body[2]) > 0.05:                                       # the turn's drift
                    dx, dy = self.DRIFT[1 if body[2] > 0 else -1]
                    body[0] += dx*abs(body[2]); body[1] += dy*abs(body[2])
            elif self.state == "sitting":
                body = np.array([-0.01, 0.0, -math.radians(6.6)/1.0]) if self.t_state < 1.0 else np.zeros(3)
                if self.t_state >= 2.0: self.state = "seated"; self.t_state = 0.0
            elif self.state == "rising":
                if self.t_state >= 1.0: self.state = "standing"; self.t_state = 0.0; self.v[:] = 0
            if self.run:
                tw = self.run["twist"]; body = np.array([0.9*tw[0], 0.0, tw[2]]) + self.rng.normal(0, [0.003, 0.002, 0.01])
                self.run["left"] -= dt
                if self.run["left"] <= 1e-9: self.run = None
            # move, then the dock
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            nx = self.x + (c*body[0] - s*body[1])*dt; ny = self.y + (s*body[0] + c*body[1])*dt
            if self.docked:
                if body[0] > 0.02: self.pull += dt
                else: self.pull = max(0.0, self.pull - dt/4)
                if self.pull > 1.5: self.docked = False; self.events.append(("released", self.t))
                else: nx, ny = self.X_DOCK, self.y
            elif nx <= self.X_DOCK:
                if abs(ny) <= self.CAPTURE[0] and abs(math.degrees(self.yaw)) <= self.CAPTURE[1]:
                    self.docked = True; nx, ny = self.X_DOCK, ny*0.3; self.events.append(("docked", self.t))
                else:
                    nx = self.X_DOCK + 0.004                                  # against the hood's side: stuck
            if self.state == "standing":                                     # the odometry: walking only, a bit short
                ob = self.boot_yaw
                d = np.array([nx - self.x, ny - self.y])*self.odom_scale
                self.odom += np.array([math.cos(ob)*d[0] - math.sin(ob)*d[1], math.sin(ob)*d[0] + math.cos(ob)*d[1]])
            self.x, self.y = nx, ny; self.yaw = (self.yaw + body[2]*dt + math.pi) % (2*math.pi) - math.pi
            self.wz = body[2]
            self.charge = min(1.0, self.charge + dt/3) if self.docked else max(0.0, self.charge - dt/3)
            self.volts = 7.60 - 0.04*(np.linalg.norm(body[:2]) > 0.01) + 0.15*self.charge + self.rng.normal(0, 0.004)

    def state_msg(self):
        with self.lock:
            moving = self.state in ("sitting", "rising") or np.linalg.norm(self.v) > 0.02 or self.run is not None
            h = (self.yaw + self.boot_yaw)/2
            cam_R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # camera axes on the trunk: z ahead, x right, y down
            w = math.sqrt(1 + np.trace(cam_R))/2
            cq = [w, (cam_R[2, 1] - cam_R[1, 2])/(4*w), (cam_R[0, 2] - cam_R[2, 0])/(4*w), (cam_R[1, 0] - cam_R[0, 1])/(4*w)]
            return {"t": self.t, "t_ns": int(self.t*1e9), "policy": self.policy(),
                    "move": {"requested": list(self.move[:3]), "applied": self.v.tolist()},
                    "head": [0, 0, 0, 0], "safety": {"fallen": False, "limp": False}, "loop": {"hz": 50.0, "missed": 0},
                    "joints": [0.0]*14, "targets": [0.0]*14, "velocities": [0.5 if moving else 0.01]*14,
                    "odom": {"position": [float(self.odom[0]), float(self.odom[1]), self.z()], "yaw": self.yaw + self.boot_yaw},
                    "imu": {"gyro": [0.0, 0.0, float(getattr(self, "wz", 0.0))], "quat": [math.cos(h), 0.0, 0.0, math.sin(h)]},
                    "battery": {"volts": round(float(self.volts), 3), "percent": 60.0},
                    "frames": {"camera": {"pos": list(self.CAM_POS), "quat": cq}}}

    CAM_POS = (0.075, 0.0, 0.085)

    def do(self, skill, command):
        with self.lock:
            if skill == "sit_toggle":
                if self.run or self.queued: return False, "a scripted move is already running"
                if self.state == "standing": self.state = "sitting"; self.t_state = 0.0; return True, None
                if self.state == "sitting": return False, "still sitting down"
                if self.state == "seated": self.state = "rising"; self.t_state = 0.0; return True, None
                return False, "already standing up"
            if skill not in ("scoot_dock", "scoot_undock", "hood_undock"):
                return False, f"no skill named {skill!r}; this robot has scoot_dock, scoot_undock, hood_undock"
            if self.state == "standing": return False, "this skill starts from the seat — sit the robot down first"
            lo, hi = mr.MicroduckRobot.RANGE
            if command is not None and any(not (a - 1e-9 <= v <= b + 1e-9) for v, a, b in zip(command, lo, hi)):
                return False, "its command is not one this skill takes"
            if self.state != "seated" or self.run or self.queued: return True, None   # accepted, then dropped by the loop
            self.queued = dict(name=skill, twist=list(command or (0, 0, 0))); return True, None

    def camera_pose(self):
        with self.lock:
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            T = mr.pose(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), [self.x, self.y, self.z()])
        cam_R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        return T @ mr.pose(cam_R, self.CAM_POS)


class Camera:
    """The duck's view of the dock's tag, as a 1280 x 720 UYVY frame through the beta calibration and its distortion."""

    def __init__(self, camera="beta"):
        w, h, fx, fy, cx, cy, dist = mr.CAMERAS[camera]
        self.w, self.h = w, h; self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]); self.dist = np.array(dist)
        uv = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(uv, self.K, self.dist, P=self.K).reshape(h, w, 2)
        self.mapx, self.mapy = und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)
        g = tag_cells(); px = 24
        self.tex = np.kron(np.where(g, 225, 25).astype(np.uint8), np.ones((px, px), np.uint8))
        s = 0.028; tx, _, tz = mr.TAG_POS
        self.corners = np.array([[tx, -s, tz + s], [tx, s, tz + s], [tx, s, tz - s], [tx, -s, tz - s]])  # tex TL TR BR BL
        self.rng = np.random.default_rng(1)

    def frame(self, T_dock_cam):
        img = np.full((self.h, self.w), 120, np.uint8)
        T_cam_dock = np.linalg.inv(T_dock_cam)
        pc = (T_cam_dock[:3, :3] @ self.corners.T).T + T_cam_dock[:3, 3]
        if np.all(pc[:, 2] > 0.05):
            uv = (self.K @ (pc/pc[:, 2:3]).T).T[:, :2].astype(np.float32)
            n = self.tex.shape[0] - 1
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), uv)
            warped = cv2.warpPerspective(self.tex, H, (self.w, self.h), flags=cv2.INTER_LINEAR, borderValue=0)
            mask = cv2.warpPerspective(np.full_like(self.tex, 255), H, (self.w, self.h), borderValue=0) > 127
            img[mask] = warped[mask]
        img = cv2.remap(img, self.mapx, self.mapy, cv2.INTER_LINEAR, borderValue=120)
        img = np.clip(img.astype(np.int16) + self.rng.normal(0, 3, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
        out = np.full((self.h, self.w*2), 128, np.uint8); out[:, 1::2] = img
        return out


def serve(path, handler):
    if os.path.exists(path): os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(path); srv.listen(16)

    def accept():
        while True:
            conn, _ = srv.accept(); threading.Thread(target=handler, args=(conn,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/tmp/fakeduck")
    ap.add_argument("--start", default="450,10,180", help="x mm, y mm, yaw deg in the dock's frame")
    ap.add_argument("--seated_docked", action="store_true", help="start docked (to try undock)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.dir, exist_ok=True)
    x, y, yaw = (float(v) for v in a.start.split(","))
    duck = Duck(x/1000, y/1000, math.radians(yaw), seed=a.seed)
    if a.seated_docked:
        duck.x, duck.y, duck.yaw, duck.state, duck.docked, duck.charge = Duck.X_DOCK, 0.0, 0.0, "seated", True, 1.0
    cam = Camera(); subs = []; slock = threading.Lock()

    def robotd(conn):
        f = conn.makefile("rb")
        try:
            for line in f:
                m = json.loads(line); mid = m.get("id"); meth = m.get("method"); p = m.get("params") or {}
                def reply(result=None, error=None):
                    msg = {"jsonrpc": "2.0", "id": mid, **({"error": error} if error else {"result": result})}
                    with slock: conn.sendall((json.dumps(msg) + "\n").encode())
                if meth == "hello": reply({"api_version": mr.API_VERSION, "daemon_version": "0.0.0-fake"})
                elif meth == "robot.subscribe":
                    reply({"accepted": True, "walk": "velstand.onnx"})
                    with slock: subs.append((conn, max(1, round(50/max(1, p.get("hz") or 50)))))
                elif meth == "robot.move": duck.move = (p.get("vx", 0.0), p.get("vy", 0.0), p.get("vyaw", 0.0), duck.t)
                elif meth == "robot.head": pass
                elif meth == "robot.do":
                    ok, why = duck.do(p.get("skill"), p.get("command"))
                    reply({"accepted": ok, **({} if ok else {"reason": why})})
                elif meth == "robot.model": reply({"asset": "beta"})
                elif meth == "robot.stop": reply({"accepted": True})
                elif mid is not None: reply(error={"code": -32601, "message": f"no method {meth}"})
        except (OSError, ValueError):
            pass

    def mediad(conn):
        f = conn.makefile("rb")
        try:
            for line in f:
                m = json.loads(line); mid = m.get("id")
                if m.get("method") == "hello":
                    conn.sendall((json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"api_version": mr.API_VERSION}}) + "\n").encode())
                elif m.get("method") == "media.frame":
                    t = time.time(); data = cam.frame(duck.camera_pose()).tobytes()
                    hdr = {"width": cam.w, "height": cam.h, "format": "UYVY", "bytes": len(data), "captured_at_unix_us": int(t*1e6), "rotate": 0}
                    conn.sendall((json.dumps({"jsonrpc": "2.0", "id": mid, "result": hdr}) + "\n").encode() + data)
                    break                                                     # one request per connection, as mediad
        except OSError:
            pass
        conn.close()

    serve(os.path.join(a.dir, "robotd.sock"), robotd); serve(os.path.join(a.dir, "media.sock"), mediad)
    track = open(os.path.join(a.dir, "track.jsonl"), "w"); k = 0; t0 = time.time()
    print("serving", a.dir, flush=True)
    while True:
        duck.tick(); k += 1
        msg = (json.dumps({"jsonrpc": "2.0", "method": "robot.state", "params": duck.state_msg()}) + "\n").encode()
        with slock:
            for conn, every in list(subs):
                if k % every: continue
                try: conn.sendall(msg)
                except OSError: subs.remove((conn, every))
        if k % 5 == 0:
            track.write(json.dumps(dict(t=round(duck.t, 2), wall=round(time.time(), 3), x=round(duck.x*1000, 1), y=round(duck.y*1000, 1), yaw=round(math.degrees(duck.yaw), 1),
                                        state=duck.state, policy=duck.policy(), docked=duck.docked, volts=round(float(duck.volts), 3),
                                        events=duck.events[-1:] if duck.events else [])) + "\n"); track.flush()
        time.sleep(max(0.0, t0 + k*0.02 - time.time()))


if __name__ == "__main__":
    main()
