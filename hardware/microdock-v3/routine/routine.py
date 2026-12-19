"""MicroDock's routine: dock, rest, undock. The sequence the simulation has run so far (docking_seated.run, then
undocking_seated.undock with an undocking schedule), written once against a small robot interface, so that the same
code runs in the simulation (sim_robot.py) and, once the robot side exists, on a Microduck.

The robot interface (one control step = 20 ms):
  robot.step(phase)                  run the current policy one step with the current command (phase: a log label)
  robot.command(vx, vy, wz, head)    the twist (m/s, rad/s) and head pose command (rad, 4: neck/head pitch, head yaw,
                                     head roll) the policies read; zeros when left out
  robot.use(name)                    the policy: "walk" (velstand), "sit" / "stand" (the sitstand's posture flag 1 / 0),
                                     "dock" (scoot_dock), "undock" (scoot_undock), "seat" (seated: the sitstand holds it)
  robot.tag()                        the duck's pose in the dock's frame from the dock's tag: (x mm, y mm, yaw deg);
                                     x from the board toward the room, y sideways, yaw 0 = facing the board
  robot.yaw()                        the heading in the same frame (deg): the tag's, carried on by the IMU
  robot.still()                      the body has come to rest (the sit's end)
  robot.connected()                  the tip is on the adapter (simulation: the tip's position; robot: see
                                     README, stall then the battery's voltage)
  robot.backed_past()                backed further than the dock can be (simulation: the trunk past the board;
                                     robot: False, the time limit stops it)
  robot.resting(flag)                the duck is docked and resting (the simulation counts lost connections then)
  robot.released(mm)                 the tip has come off: more than mm off the face (simulation); the USB power gone
                                     (robot, when it has a signal); only the free= schedules ask
  robot.scooted_out(mm)              scooted mm out since the undocking began (simulation only; the robot can't tell,
                                     so its schedule runs to its end)
  robot.mark(name)                   a moment worth logging ("after_turn", "after_sit"): the backend records its pose

Everything here is plain Python and the undocking schedule (undock_strategies.Schedule); no simulator.
"""
import math
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim"))
import undock_strategies as ustr


class Params:
    """The routine's settings for the robot, checked in the simulation under the runtime's rules (swing_trials --routine
    --routine_params robot --runtime all). The simulation's older trials ran docking_seated's (sim_robot.LEGACY)."""
    xturn = 200.0        # the turn point: the trunk this far from the board (mm), by the tag
    yaim = 0.0           # the approach aims at this y (mm): the dock's axis
    lookahead = 100.0    # the approach steers for the aim line this far ahead (mm)
    approach_vx = 0.3    # walking to the turn point (m/s)
    approach_tries = 3   # stopped further than approach_tol off the aim line (mm): back off facing the dock, to backoff_mm
    approach_tol = 12.0  # past the turn point (at most backoff_s), and come in again, this many times in all
    backoff_vx = -0.4    # the walk's trained limit: in the simulation it doesn't start backwards for less
    backoff_mm = 250.0
    backoff_s = 4.0
    turn_dir = 1         # the turn's direction: 1 always counterclockwise (seen from above), -1 always clockwise, 0 the
                         # shorter way. One direction makes the turn's sideways drift repeatable (sd 4 mm); counterclockwise
                         # drifts least (simulation: 2 mm as trained, 12 mm under the runtime's rules; clockwise 35 and 59)
    turn_wz = 1.0        # the turn's coarse rate (rad/s), then turn_fine near the heading. The walk barely moves for
    turn_fine = (0.6, 0.45)  # less from standing (0.5 rad/s: 6 to 13 deg in 3 s), so no small corrections at the stop
    sit_yaw = 6.6        # the sit turns the duck by about -sit_yaw (deg): turn that much further first
    yawt = 0.0           # the heading to back in on (deg, dock frame)
    sit_s = 4.0          # the longest sit (s)
    sit_until_still = True
    sit_min_s = 2.0      # hand over no sooner than this (s): the runtime refuses seated skills until the sit has settled
    handover_s = 0.0     # seated on the docking policy before backing in (s)
    vback = -0.05        # backing in (m/s)
    kyaw = 0.03          # the heading hold (rad/s per deg)
    max_back_s = 12.0    # the longest back-in (s)
    hold = 2.0           # the rest after docking (s; the trials' "rest" before undocking)
    rest_on = "dock"     # resting on: "dock", the docking policy at a zero twist; "seat", the sit/stand holding the seat
                         # (what the runtime does when no skill runs)
    still_on = "undock"  # the pause before standing up: "undock", the undocking policy at a zero twist; "seat", the sit/stand
                         # holding the seat (hood_undock wants it: from its own resting posture 32 of 600 rises fell back)
    walk_vx = 0.3        # walking off (m/s)
    stand_s = 1.0        # standing up (s): the runtime's rise, then its walk
    walk_s = 5.5         # walking off (s)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def sign(v):
    return 1.0 if v > 0 else -1.0 if v < 0 else 0.0


def dock(robot, P=Params):
    """Find the dock, turn, sit, back in until connected, rest. Returns what happened (the log is the robot's)."""
    out = dict(con_step=None, steps=0)
    n = [0]
    def step(phase):
        robot.step(phase); n[0] += 1
    robot.use("walk")
    for _ in range(40): robot.command(); step("look")
    out["retries"] = 0
    for attempt in range(P.approach_tries):
        # walk onto the dock's axis by the tag; stop at the turn point
        for _ in range(1500):
            x, y, yaw = robot.tag()
            des = math.degrees(math.atan2(-(y - P.yaim), -P.lookahead)); e = wrap(des - yaw)
            robot.command(P.approach_vx, 0.0, clip(0.035*e, -0.5, 0.5)); step("approach")
            if robot.tag()[0] <= P.xturn: break
        for _ in range(20): robot.command(); step("stop")
        if abs(robot.tag()[1] - P.yaim) <= P.approach_tol or attempt == P.approach_tries - 1: break
        out["retries"] += 1                                    # off the line: back off, facing the dock, and come in again
        for _ in range(int(P.backoff_s*50)):
            x, y, yaw = robot.tag()
            if x >= P.xturn + P.backoff_mm: break
            back = 180.0 - math.degrees(math.atan2(y - P.yaim, 200.0))   # backing up toward the aim line too
            robot.command(P.backoff_vx, 0.0, clip(0.035*wrap(back - yaw), -0.5, 0.5)); step("backoff")
        for _ in range(20): robot.command(); step("stop")
    robot.mark("at_stop")
    yaw_turn = P.yawt + P.sit_yaw                     # the sit turns the duck by about -sit_yaw: turn that much further first
    d0 = P.turn_dir or (1.0 if wrap(yaw_turn - robot.yaw()) > 0 else -1.0)
    for _ in range(600):
        e = wrap(yaw_turn - robot.yaw())
        if abs(e) < 10: break
        robot.command(0.0, 0.0, d0*P.turn_wz); step("turn")
    for _ in range(250):
        e = wrap(yaw_turn - robot.yaw())
        if abs(e) < 1.0: break
        robot.command(0.0, 0.0, sign(e)*(P.turn_fine[0] if abs(e) > 4 else P.turn_fine[1])); step("turn")
    for _ in range(25): robot.command(); step("settle")
    robot.mark("after_turn")
    # sit (the sitstand's posture flag 1), then hand over to the docking policy
    robot.use("sit"); still = 0
    for k in range(int(P.sit_s*50)):
        robot.command(); step("sit")
        if P.sit_until_still:                          # hand over as soon as the sit is done (it takes about 1 s)
            still = still + 1 if robot.still() else 0
            if k >= int(round(P.sit_min_s*50)) and still >= 5: break
    robot.mark("after_sit")
    robot.use("dock")
    for _ in range(int(P.handover_s*50)): robot.command(); step("seated")
    # back in, holding the heading, until the tip meets the adapter
    for _ in range(int(P.max_back_s*50)):
        e = wrap(P.yawt - robot.yaw())
        robot.command(P.vback, 0.0, clip(P.kyaw*e, -0.3, 0.3)); step("backin")
        if out["con_step"] is None and robot.connected(): out["con_step"] = n[0]
        if robot.connected() or robot.backed_past(): break
    robot.resting(out["con_step"] is not None)
    if P.rest_on == "seat": robot.use("seat")
    for _ in range(int(P.hold*50)): robot.command(); step("docked")
    out["ok"] = robot.connected(); out["steps"] = n[0]
    return out


def undock(robot, schedule=ustr.RECOMMENDED, P=Params, out_mm=None):
    """Scoot out on the undocking schedule, pause, stand up, walk off. out_mm: stop scooting once this far out (the
    simulation's knowledge; None on the robot)."""
    sched = ustr.Schedule(schedule, kyaw=P.kyaw)
    robot.use("undock")
    while not sched.done:
        off = bool(sched.free) and robot.released(sched.free[1])      # the tip off (free= schedules only)
        vx, vy, wz, head = sched.step(wrap(P.yawt - robot.yaw()), released=off)
        robot.command(vx, vy, wz, head); robot.step("scoot")
        if out_mm is not None and robot.scooted_out(out_mm): break
    robot.command()
    if P.still_on == "seat": robot.use("seat")              # the sitstand holds the seat (robotd's hand-back), its own posture
    for _ in range(int(round(sched.still*50))): robot.step("still")
    robot.use("stand")
    for _ in range(int(P.stand_s*50)): robot.command(); robot.step("stand")
    robot.use("walk")
    for _ in range(int(P.walk_s*50)): robot.command(P.walk_vx); robot.step("walk")
    return dict(freed_step=sched.freed, scoot_steps=sched.k)
