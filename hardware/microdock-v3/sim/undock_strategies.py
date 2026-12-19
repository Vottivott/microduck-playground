"""Undocking strategies for the released scoot policies (swing_trials --strategy): what the duck is told to do while it
scoots out, as a schedule of the commands it was trained on. The scoot policy (microdock-v2/policy/scoot_undock.onnx)
takes a twist [vx, vy, wz] and a head pose [neck_pitch, head_pitch, head_yaw, head_roll] (deltas, rad); the released
undocking only asks vx 0.05 with the heading held (undocking_seated.undock).

A strategy is a comma list of key=value (all optional; the released undocking is the empty strategy):
  vx=0.05            the forward command (m/s)
  pulse=T:lo:hi      vx alternates hi then lo, each half of a T s period (stop-and-go)
  rock=tb:tf:vb      vx vb (backward, < 0) for tb s, then vx for tf s, repeated (push in, pull out)
  wz=A:T             a yaw rate wiggle A sin(2 pi t / T) (rad/s) on top of the heading hold
  neck=a, head=a     the neck / head pitch command (rad) while scooting
  hyaw=A:T           a head yaw wiggle A sin(2 pi t / T) (rad)
  nod=A:T            a neck pitch nod A sin(2 pi t / T) (rad) on top of neck
  roll=a             the head roll command (rad)
  ramp=s             the head and neck commands ease in over s seconds (0: at once)
  scoot=s            the longest scoot before the duck stands up anyway (s; default 10, 0: stand up at once)
  start=s            two phases: until s seconds the keys prefixed a_ (a_vx, a_head, ...; none: the released scoot),
                     then the others, timed from s (e.g. start=5,neck=-0.39,rock=0.5:1.0:-0.08: rock only if still stuck)
  burst=on:off       rock (and wz) only in bursts on s long, each followed by off s of plain forward scooting
  final=s:v          open loop: the last s seconds of the scoot (see scoot) a plain scoot at v, head straight
  still=s            how long the duck sits still (the all-zero command) between the scoot and standing up (default 0.5)
  free=v[:mm[:s]]    closed loop: once the tip is mm (default 1.5) off the face, drop the rest and scoot at v (head
                     straight), for s seconds and then stand up (default: until the scoot's time is up). Needs the duck
                     to know it came off: the USB power going away, the signal docking stops on. Without it, a backward
                     stroke after the release can bring the tip back to the magnet
The head and neck go back to zero before the duck stands up. The trained ranges (the butt walk): vx -0.10..0.06,
wz +-0.3, neck/head pitch +-0.39, head yaw +-0.49, head roll +-0.11; past them the policy is off its training.
Besides undocking_seated's measures, release_any_s / release_phase say when the tip first got 4 mm off in any phase
(standing up can pull it off too).

On the robot: Schedule (no simulator in it; the simulation runs the same class) gives the scoot's commands, one control
step at a time (50 Hz), for the undocking policy, then the routine goes on as undocking_seated's: sched.still seconds
still (the all-zero command), the sitstand standing up (its posture flag 0) for 3.5 s, the velstand walking off.

    sched = Schedule()                       # RECOMMENDED; Schedule(RECOMMENDED_POWER) with a USB power signal
    yaw0 = yaw now                           # hold the heading it docked with
    while not sched.done:
        vx, vy, wz, head = sched.step(wrap(yaw0 - yaw now, deg), released=usb_power_lost)
        command = [vx, vy, wz] + list(head) + [0]*6                # the undocking policy's 13 command inputs
        run scoot_undock.onnx one step with it

RECOMMENDED: nod (the neck pitch 0.3 sin(2 pi t)) while scooting out at 5 cm/s for 7 s; then the neck pitched forward
(-0.39, eased in over 0.5 s) while it rocks: 0.5 s backward at 8 cm/s, 1 s forward at 8 cm/s; a plain scoot at 5 cm/s,
head straight, for the last 3 of the 20 s; then 1.5 s still before standing up (with 0.5 s a quarter of the ducks that
were out fell standing up). The duck can't tell when it is out, so after an early release it keeps
going: 0.5-0.8 m on its seat by the end (leave room in front of the dock).
RECOMMENDED_POWER: the same until the tip comes off (the simulation calls it off at 0.8 mm; on the robot, when the USB
power goes away), then a plain scoot at 6 cm/s for 3 s, 1.5 s still, and stand up (70 mm out took 1.1 s after the
release, median; 1.6 s at the 90th percentile). Rehearsed as on the robot (no stop at 70 mm; 30 cells x 30 starts):
402 of 752 seated out and 367 walked off, against 244 and 233 for the released undocking; RECOMMENDED 395 and 334.
Docking stops on USB power appearing, so the routine on the robot needs the power signal anyway; neither is
implemented there yet.
8 cm/s is a little past the 6 cm/s the policy trained to; the rest is inside its training. In the simulation both beat
the released undocking in every rim and cup cell and across seat friction, hood springs, cable, supply voltage and
servo delay; a servo delay shorter than the training's hurts all of them alike.
"""
import contextlib, io, math

import numpy as np


def parse(s):
    """The strategy string as a dict of floats / tuples."""
    out = {}
    for part in (p for p in (s or "").split(",") if p):
        k, v = part.split("=")
        vals = tuple(float(x) for x in v.split(":"))
        out[k] = vals[0] if len(vals) == 1 else vals
    return out


def commands(S, t):
    """The scoot commands at t s into the scoot: (vx, wz offset, head offsets [neck, head, yaw, roll])."""
    if "final" in S:
        if t >= S.get("scoot", 10.0) - S["final"][0]: return S["final"][1], 0.0, np.zeros(4, dtype=np.float32)
        S = {k: v for k, v in S.items() if k != "final"}
    if "start" in S:
        if t < S["start"]: return commands({k[2:]: v for k, v in S.items() if k.startswith("a_")}, t)
        return commands({k: v for k, v in S.items() if not k.startswith("a_") and k not in ("start", "scoot")}, t - S["start"])
    vx = S.get("vx", 0.05)
    if "pulse" in S:
        T, lo, hi = S["pulse"]; vx = hi if (t % T) < T/2 else lo
    on = True
    if "burst" in S:
        b_on, b_off = S["burst"]; on = (t % (b_on + b_off)) < b_on
    if "rock" in S and on:
        tb, tf, vb = S["rock"]; vx = vb if (t % (tb + tf)) < tb else vx
    dwz = 0.0
    if "wz" in S and on:
        A, T = S["wz"]; dwz = A*math.sin(2*math.pi*t/T)
    ease = min(1.0, t/S["ramp"]) if S.get("ramp", 0.0) > 0 else 1.0
    head = np.zeros(4, dtype=np.float32)
    head[0] = S.get("neck", 0.0)*ease; head[1] = S.get("head", 0.0)*ease; head[3] = S.get("roll", 0.0)*ease
    if "nod" in S:
        A, T = S["nod"]; head[0] += A*math.sin(2*math.pi*t/T)
    if "hyaw" in S:
        A, T = S["hyaw"]; head[2] = A*math.sin(2*math.pi*t/T)
    return vx, dwz, head


RECOMMENDED = "start=7,scoot=20,a_nod=0.3:1.0,neck=-0.39,ramp=0.5,rock=0.5:1.0:-0.08,vx=0.08,final=3:0.05,still=1.5"
RECOMMENDED_POWER = "start=7,scoot=20,a_nod=0.3:1.0,neck=-0.39,ramp=0.5,rock=0.5:1.0:-0.08,vx=0.08,free=0.06:0.8:3,still=1.5"


class Schedule:
    """The scoot out of the dock as commands for the undocking policy, one control step at a time (see the module's
    docstring for its place in the routine). step() returns (vx, vy, wz, head): the twist command (m/s, rad/s) and the
    head pose command [neck_pitch, head_pitch, head_yaw, head_roll] (rad, deltas from the default pose)."""

    def __init__(self, strategy=RECOMMENDED, hz=50, kyaw=0.03, wz_hold=0.3):
        self.S = parse(strategy) if isinstance(strategy, str) else dict(strategy)
        f = self.S.get("free"); self.free = None if f is None else (f if isinstance(f, tuple) else (f, 1.5))
        self.after = None if not self.free or len(self.free) < 3 else int(round(self.free[2]*hz))  # steps after the release
        self.hz, self.kyaw, self.wz_hold = hz, kyaw, wz_hold       # the heading hold: kyaw rad/s per degree, at most wz_hold
        self.n = int(round(self.S.get("scoot", 10.0)*hz)); self.k = 0; self.freed = None
        self.still = self.S.get("still", 0.5)                        # then sit still this long (s) before standing up

    @property
    def done(self):
        """The scoot is over: sit still 0.5 s, then stand up."""
        return self.k >= self.n or (self.after is not None and self.freed is not None and self.k >= self.freed + self.after)

    @property
    def t(self):
        return self.k/self.hz

    def step(self, yaw_error_deg, released=False):
        """The commands for this control step. yaw_error_deg: the heading to hold minus the heading now (deg, wrapped);
        released: the tip has come off (the USB power went away); only a free= schedule uses it, from then on."""
        if self.free and self.freed is None and released: self.freed = self.k
        vx, dwz, head = (self.free[0], 0.0, np.zeros(4, dtype=np.float32)) if self.freed is not None else commands(self.S, self.k/self.hz)
        wz = float(np.clip(self.kyaw*yaw_error_deg, -self.wz_hold, self.wz_hold)) + dwz
        self.k += 1
        return vx, 0.0, wz, head


def make_undock(us, strategy):
    """undocking_seated.undock with the scoot's commands from the strategy (the rest as there)."""
    S = parse(strategy); dg, dk, DOCK = us.dg, us.dk, us.DOCK

    def undock(model, data, bc, pol, sess, out_mm=70.0):
        import mujoco
        hb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hood"); L = []
        def step(ph, vx=0.0, wz=0.0):
            with contextlib.redirect_stdout(io.StringIO()):
                pol.set_vel_cmd(vx, 0.0, wz)
                dg.step_control(model, data, bc, pol, frame_cb=lambda k: dk.magnet(model, data))
            e = dk.tip_error(model, data)
            L.append((ph, data.qpos[0]*1000, data.qpos[2]*1000, us.tilt_deg(data), float(e[0]), us.hood_force(model, data, hb),
                      dg.yaw_deg(data), data.qpos[0]*1000, data.qpos[1]*1000))
        x0 = data.qpos[0]*1000; yaw_d = dg.yaw_deg(data)
        pol.sit_mode = False; pol.current_policy = "walking"; pol.ort_session = sess
        sched = Schedule(S, kyaw=DOCK.kyaw)                          # the robot's code; the tip off = the power gone
        while not sched.done:
            off = bool(sched.free) and float(dk.tip_error(model, data)[0]) > sched.free[1]
            vx, _, wz, head = sched.step(dg.wrap(DOCK.yawt - dg.yaw_deg(data)), released=off)
            pol.head_offset = head
            step("scoot", vx, wz)
            if data.qpos[0]*1000 >= x0 + out_mm: break
        freed = sched.freed
        pol.head_offset = np.zeros(4, dtype=np.float32)
        out = data.qpos[0]*1000 - x0
        for _ in range(int(round(S.get("still", 0.5)*50))): step("still")
        pol.sit_mode = False; pol.current_policy = "sit"; pol.ort_session = pol.sit_session
        for _ in range(175): step("stand")
        pol.sit_mode = False; pol.current_policy = "walking"; pol.ort_session = pol.walking_session
        for _ in range(150): step("walk", 0.3)
        sc = [q for q in L if q[0] == "scoot"]; st = [q for q in L if q[0] == "stand"]; wk = [q for q in L if q[0] == "walk"]
        rel = next((i for i, q in enumerate(sc) if q[4] > 4.0), None)
        rel_any = next((i for i, q in enumerate(L) if q[4] > 4.0), None)
        walk_mm = math.hypot(*(np.array(wk[-1][7:9]) - np.array(wk[0][7:9])))
        return dict(out_mm=round(out, 1), release_s=None if rel is None else round(rel/50, 2), scoot_s=round(len(sc)/50, 2),
                    release_any_s=None if rel_any is None else round(rel_any/50, 2), release_phase=None if rel_any is None else L[rel_any][0],
                    scoot_max_x_mm=round(max((q[1] for q in sc), default=x0) - x0, 1), freed_s=None if freed is None else round(freed/50, 2),
                    scoot_max_yaw=round(max((abs(dg.wrap(q[6] - yaw_d)) for q in sc), default=0.0), 1),
                    scoot_max_tilt=round(max((q[3] for q in sc), default=0.0), 1), scoot_max_hood_force=round(max((q[5] for q in sc), default=0.0), 1),
                    stood=bool(st[-1][2] > 100 and st[-1][3] < 20), stand_max_hood_force=round(max(q[5] for q in st), 1),
                    walk_mm=round(walk_mm, 1), walked=bool(wk[-1][2] > 100 and max(q[3] for q in wk) < 45 and walk_mm > 100.0))
    return undock
