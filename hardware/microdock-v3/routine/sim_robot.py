"""The routine's robot in the CPU simulation: the MuJoCo duck at the dock (docking_seated's machinery), its policies
(the PolicyInference wrapper), the tag estimate as the truth plus the trial's error.

make_run() and make_undock() give drop-in replacements for docking_seated.run and undock_strategies.make_undock built on
routine.py, so that swing_trials can run the routine itself (--routine) and give the same results bit for bit.
"""
import contextlib, io, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import routine
import undock_strategies as ustr


class SimRobot:
    """routine.py's robot interface on the simulated duck. noise: the tag estimate's error (mm, mm, deg)."""

    def __init__(self, ds, us, model, data, bc, pol, p=None, noise=(0.0, 0.0, 0.0), rec=None, undock_session=None, window=None,
                 rt_from=None, rt_cfg=None):
        import mujoco
        self.ds, self.us, self.dg, self.dk = ds, us, ds.dg, ds.dk
        self.model, self.data, self.bc, self.pol, self.p = model, data, bc, pol, p
        self.nx, self.ny, self.nyaw = noise; self.rec = rec; self.undock_session = undock_session
        self.vel = (0.0, 0.0, 0.0); self.head = np.zeros(4, dtype=np.float32)
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.hz = model.jnt_qposadr[jid("hood_z")]; self.hy = model.jnt_qposadr[jid("hood_y")]
        self.btn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "power_button")
        self.hb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hood")
        self.pressed = 0; self.drops = 0; self.rest = False; self.marks = {}; self.err = None; self.x0 = None; self.con_run = 0
        self.log = {"phase": [], "err": [], "hood": []}; self.L = []          # docking_seated's log; the undocking's rows
        # window (s): run "dock" and "undock" as the runtime runs a skill: the command latched for a window, the head
        # inputs zero, and between chained windows one tick of the sit/stand holding the seat. None: live commands.
        self.window = window; self.cur = None; self.win_left = 0; self.win_cmd = None; self.chained = False
        # rt_from: the policy from which on the runtime's rules hold (latency.RUNTIME = rt_cfg, and the skill windows)
        self.rt_from, self.rt_cfg, self.rt_on = rt_from, rt_cfg, False

    # -- the interface
    def command(self, vx=0.0, vy=0.0, wz=0.0, head=None):
        self.vel = (vx, vy, wz); self.head = np.zeros(4, dtype=np.float32) if head is None else head

    def step(self, phase):
        vel, head = self.vel, self.head
        if self.window and self.rt_on and self.cur in ("dock", "undock"):
            if self.win_left <= 0:
                if self.chained: self._gap(phase)
                self.chained = True; self.win_cmd = self.vel; self.win_left = int(round(self.window*50))
            vel, head = self.win_cmd, np.zeros(4, dtype=np.float32); self.win_left -= 1
        self._tick(phase, vel, head)

    def _gap(self, phase):
        """The sit/stand holding the seat between two skill windows: RUNTIME["gap"] ticks (the window's end, and the next
        request's way to the robot)."""
        pol = self.pol; saved = (pol.sit_mode, pol.current_policy, pol.ort_session)
        pol.sit_mode = True; pol.current_policy = "sit"; pol.ort_session = pol.sit_session
        for _ in range(RUNTIME.get("gap", 1)): self._tick(phase, (0.0, 0.0, 0.0), np.zeros(4, dtype=np.float32))
        pol.sit_mode, pol.current_policy, pol.ort_session = saved

    def _tick(self, phase, vel, head):
        m, d = self.model, self.data
        with contextlib.redirect_stdout(io.StringIO()):
            self.pol.head_offset = head
            self.pol.set_vel_cmd(*vel)
            self.dg.step_control(m, d, self.bc, self.pol, frame_cb=lambda k: self.dk.magnet(m, d))
        for ci in range(d.ncon):
            c = d.contact[ci]
            if self.btn in (c.geom1, c.geom2) and self.hb in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                self.pressed += 1; break
        e = self.dk.tip_error(m, d); self.err = e; self.con_run = self.con_run + 1 if self.dk.connected(e) else 0
        if TRACE is not None: TRACE.append((phase, float(e[0]), float(e[1]), float(e[2])))
        if self.rest and not self.dk.connected(e): self.drops += 1
        self.log["phase"].append(phase); self.log["err"].append(e.tolist())
        self.log["hood"].append([d.qpos[self.hz]*1e3, d.qpos[self.hy]*1e3])
        if phase in ("scoot", "still", "stand", "walk"):
            self.L.append((phase, d.qpos[0]*1000, d.qpos[2]*1000, self.us.tilt_deg(d), float(e[0]),
                           self.us.hood_force(m, d, self.hb), self.dg.yaw_deg(d), d.qpos[0]*1000, d.qpos[1]*1000))
        if self.rec: self.rec(phase)

    def use(self, name):
        pol = self.pol; self.cur = name; self.win_left = 0; self.chained = False
        if name == "seat":                                    # already seated: the sitstand (posture flag 1) holds it
            pol.sit_mode = True; pol.current_policy = "sit"; pol.ort_session = pol.sit_session
            return
        if self.rt_from is not None and (self.rt_on or name == self.rt_from):
            self.rt_on = True; self.us.latency.RUNTIME = self.rt_cfg
        if name == "sit":
            with contextlib.redirect_stdout(io.StringIO()): pol.toggle_sit()
            return
        sess = dict(walk=pol.walking_session, dock=getattr(pol, "dock_session", None), undock=self.undock_session,
                    stand=pol.sit_session)[name]
        pol.sit_mode = False; pol.current_policy = "sit" if name == "stand" else "walking"; pol.ort_session = sess

    def X(self): return self.data.qpos[0]*1000

    def Y(self): return self.data.qpos[1]*1000

    def yaw(self): return self.dg.yaw_deg(self.data) + self.nyaw

    def tag(self): return (self.X() + self.nx, self.Y() + self.ny, self.yaw())

    def still(self):
        d = self.data
        moving = np.linalg.norm(d.qvel[:3]) > 0.005 or np.max(np.abs(d.qvel[np.array(self.bc.dof_indexes)])) > 0.1
        return not moving

    def connected(self):
        """The routine's view: the tip on the adapter for RUNTIME["connect_delay"] s (a robot sees charging late), or
        never (None)."""
        dl = RUNTIME.get("connect_delay", 0.0)
        return dl is not None and self.con_run > int(round(dl*50))

    def backed_past(self): return self.X() < self.p.dock_x - 15

    def resting(self, flag): self.rest = flag or bool(self.dk.connected(self.err))      # drops counted from the truth

    def released(self, mm): return float(self.dk.tip_error(self.model, self.data)[0]) > mm

    def scooted_out(self, mm): return self.data.qpos[0]*1000 >= self.x0 + mm

    def mark(self, name):
        d = self.data
        self.marks[name] = (self.X(), self.Y(), self.dg.yaw_deg(d)) + ((d.qpos[2]*1000,) if name == "after_sit" else ())


LEGACY = dict(turn_dir=0, lookahead=150.0, sit_min_s=0.6, stand_s=3.5, walk_s=3.0, approach_tries=1)
# docking_seated's and undocking_seated's values, which the trials ran before the routine existed (with DOCK's)
OVERRIDES = {}                                 # the routine's settings a run changes (swing_trials --routine_set)


def params_from(a, robot=False):
    """routine.Params as the robot runs it (robot=True), or as the older trials docked: docking_seated's namespace's
    values (undocking_seated.DOCK) and LEGACY. Then OVERRIDES."""
    P = type("P", (routine.Params,), {})
    if not robot:
        for k in ("xturn", "yaim", "sit_yaw", "yawt", "sit_s", "handover_s", "vback", "kyaw", "max_back_s", "hold"):
            setattr(P, k, getattr(a, k))
        P.sit_until_still = getattr(a, "sit_until_still", False)
        for k, v in LEGACY.items(): setattr(P, k, v)
    for k, v in OVERRIDES.items():
        assert hasattr(routine.Params, k), k
        setattr(P, k, tuple(v) if isinstance(v, list) else v)
    return P


RUNTIME = dict(window=0.5, gap=1, sit_min_s=2.0, stand_s=1.0, connect_delay=0.0)
TRACE = None                                   # a list: every control step's (phase, tip error x, y, z mm) (swing_trials --save)
# As the runtime runs it (make_run / make_undock runtime=): skills in 0.5 s windows, seated skills only after the sit has
# settled for 2 s, the rise 1 s and then the walk; latency.RUNTIME holds the target rules. runtime: None (as trained),
# "undock" (from the undocking on), "backin" (from the docking policy on), "all".
RT_FROM = dict(all="walk", backin="dock", undock=None)


def make_run(ds, us, runtime=None, rt_cfg=None, robot_params=False):
    """docking_seated.run through the routine (rest="policy" only, as the trials dock)."""
    def run(model, data, bc, pol, p, a, x0, y0, yaw0, nx, ny, nyaw, rec=None):
        assert a.rest == "policy", "the routine rests on the docking policy"
        with contextlib.redirect_stdout(io.StringIO()):
            ds.dg.reset(model, data, bc, pol, x=x0/1000, y=y0/1000, yaw=math.radians(yaw0), z=0.125)
        us.latency.RUNTIME = None
        rt_from = RT_FROM.get(runtime) if runtime else None
        robot = SimRobot(ds, us, model, data, bc, pol, p, (nx, ny, nyaw), rec, window=RUNTIME["window"] if rt_from else None,
                         rt_from=rt_from, rt_cfg=rt_cfg)
        P = params_from(a, robot_params)
        if rt_from: P.sit_min_s = max(P.sit_min_s, RUNTIME["sit_min_s"])
        o = routine.dock(robot, P); log = robot.log
        # ok: the truth at the end, whatever the routine saw
        return dict(ok=bool(robot.dk.connected(robot.err)), button_contacts=robot.pressed, err=np.array(robot.err).round(2).tolist(),
                    after_turn=[round(v, 1) for v in robot.marks["after_turn"]], at_stop=[round(v, 1) for v in robot.marks["at_stop"]], after_sit=[round(v, 1) for v in robot.marks["after_sit"]],
                    con_step=o["con_step"], hood=[round(v, 2) for v in log["hood"][-1]], trunk_z=round(data.qpos[2]*1000, 1),
                    usb_drops=robot.drops, turn_s=round(log["phase"].count("turn")/50, 2), retries=o.get("retries", 0), log=log)
    return run


def make_undock(us, strategy, runtime=None, rt_cfg=None, robot_params=False):
    """undock_strategies.make_undock's undock through the routine: the same measures from the same rows."""
    dg = us.dg

    def undock(model, data, bc, pol, sess, out_mm=70.0):
        robot = SimRobot(us.ds, us, model, data, bc, pol, undock_session=sess,     # the true heading, as the trials undock
                         window=RUNTIME["window"] if runtime else None, rt_from="undock" if runtime else None, rt_cfg=rt_cfg)
        robot.x0 = x0 = data.qpos[0]*1000; yaw_d = dg.yaw_deg(data)
        P = params_from(us.DOCK, robot_params)
        if runtime and not robot_params: P.stand_s, P.walk_s = RUNTIME["stand_s"], 3.0 + 3.5 - RUNTIME["stand_s"]
        try: o = routine.undock(robot, strategy or "vx=0.05", P, out_mm=out_mm)
        finally: us.latency.RUNTIME = None
        L = robot.L; sc = [q for q in L if q[0] == "scoot"]; st = [q for q in L if q[0] == "stand"]; wk = [q for q in L if q[0] == "walk"]
        out = sc[-1][1] - x0 if sc else 0.0
        rel = next((i for i, q in enumerate(sc) if q[4] > 4.0), None)
        rel_any = next((i for i, q in enumerate(L) if q[4] > 4.0), None)
        walk_mm = math.hypot(*(np.array(wk[-1][7:9]) - np.array(wk[0][7:9])))
        freed = o["freed_step"]
        return dict(out_mm=round(out, 1), release_s=None if rel is None else round(rel/50, 2), scoot_s=round(len(sc)/50, 2),
                    release_any_s=None if rel_any is None else round(rel_any/50, 2), release_phase=None if rel_any is None else L[rel_any][0],
                    scoot_max_x_mm=round(max((q[1] for q in sc), default=x0) - x0, 1), freed_s=None if freed is None else round(freed/50, 2),
                    scoot_max_yaw=round(max((abs(dg.wrap(q[6] - yaw_d)) for q in sc), default=0.0), 1),
                    scoot_max_tilt=round(max((q[3] for q in sc), default=0.0), 1), scoot_max_hood_force=round(max((q[5] for q in sc), default=0.0), 1),
                    stood=bool(st[-1][2] > 100 and st[-1][3] < 20), stand_max_hood_force=round(max(q[5] for q in st), 1),
                    walk_mm=round(walk_mm, 1), walked=bool(wk[-1][2] > 100 and max(q[3] for q in wk) < 45 and walk_mm > 100.0))
    return undock
