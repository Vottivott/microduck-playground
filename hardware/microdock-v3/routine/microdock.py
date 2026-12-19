"""MicroDock's routine on a Microduck: python microdock.py COMMAND [options]

  setup       what to do once: the ssh tunnel, and the two scoot skills to add on the robot
  tag         where the duck is in the dock's frame, from the tag, twice a second (Ctrl-C to stop)
  dryrun      walk up, turn and sit, and stop there: measure how far off the dock's centre line the duck sits
  calibrate   --offset_mm X: that measurement, to correct the aim (kept in --settings)
  dock        walk up, turn, sit, back in, then rest on the docking policy until Ctrl-C (or --rest_s)
  undock      scoot out (the open-loop schedule), stand up, walk off
  cycle       dock, rest --rest_s, undock

The duck starts standing and driving (Start pressed on the pad), facing the dock from 30 to 60 cm away. It never sends
robot.enable: enabling a seated duck makes it stand up, which would pull the tip out of the dock.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import routine
import microduck_robot as mr

SETTINGS = os.path.expanduser("~/.config/microdock/routine.json")


def load_params(path):
    P = type("P", (routine.Params,), {})
    if os.path.exists(path):
        for k, v in json.load(open(path)).items():
            if hasattr(routine.Params, k): setattr(P, k, tuple(v) if isinstance(v, list) else v)
    return P


def setup(a):
    lo, hi = mr.MicroduckRobot.RANGE
    rng = f"--command-min {','.join(map(str, lo))} --command-max {','.join(map(str, hi))}"
    print(f"""Once, on the robot (ssh microduck@<robot>):

  sudo robotctl configure                 # policy.allow_community = true, for a policy from the Hub
  sudo robotctl policy add scoot_dock HannesVonEssen/microduck-backwards-scoot --entry-pose seated --hold {mr.MicroduckRobot.WINDOW_S} --command -0.05,0,0 {rng}
  sudo robotctl policy add scoot_undock /home/microduck/scoot_undock.onnx --entry-pose seated --hold {mr.MicroduckRobot.WINDOW_S} --command 0.05,0,0 {rng}

  (scoot_undock.onnx from hardware/microdock-v2/policy/, copied over first: scp it to microduck@<robot>:)

  The trained undocking (out in a fraction of a second, then a plain scoot), beside the released one:

  sudo robotctl policy add hood_undock /home/microduck/hood_undock.onnx --entry-pose seated --hold {mr.MicroduckRobot.WINDOW_S} --command 0.05,0,0 {rng}

  and undock with: microdock.py undock --undock_skill hood_undock --strategy vx=0.05,scoot=4,still=1.5, with
  "still_on": "seat" in the settings (the pause on the sit/stand's seat before standing up)

Each time, from this machine, in a terminal of its own (the robot's two sockets, here):

  ssh -N -L /tmp/robotd.sock:/run/robotd.sock -L /tmp/media.sock:/run/mediad/media.sock microduck@<robot>

then: python microdock.py tag --robotd /tmp/robotd.sock --media /tmp/media.sock""")


def connect(a):
    return mr.MicroduckRobot(a.robotd, a.media, camera=a.camera, log=a.log, rise_v=a.rise_v, skills=dict(undock=a.undock_skill))


def tag(a):
    robot = connect(a)
    try:
        while True:
            for _ in range(25): robot.step("look")
            e = robot.estimate(); f = robot.fix
            print(f"tag {'seen' if f else 'not seen'}" + (f" {time.time() - f['t']:.1f} s ago" if f else "")
                  + ("" if e is None else f"  trunk x {e[0]:6.1f} mm  y {e[1]:6.1f} mm  yaw {e[2]:6.1f} deg"), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()


def run_dock(robot, P, dry=False):
    if not robot.wait_for_tag(10.0): raise SystemExit("the dock's tag isn't in view: face the duck to the dock, 30 to 60 cm away")
    if dry:
        P = type("D", (P,), dict(max_back_s=0.0, hold=0.0))
    o = routine.dock(robot, P)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "tag", "dryrun", "calibrate", "dock", "undock", "cycle"])
    ap.add_argument("--robotd", default="/tmp/robotd.sock"); ap.add_argument("--media", default="/tmp/media.sock")
    ap.add_argument("--camera", default="auto", choices=["auto", "beta", "alpha"], help="the head camera's calibration")
    ap.add_argument("--settings", default=SETTINGS, help="the routine's settings for this duck (routine.Params' names)")
    ap.add_argument("--log", default=f"microdock_{time.strftime('%Y%m%d_%H%M%S')}.jsonl", help="every step and sighting")
    ap.add_argument("--rise_v", type=float, default=None, help="the battery's rise that means charging (V)")
    ap.add_argument("--undock_skill", default="scoot_undock", help="the undocking skill's name on the robot (hood_undock: the trained one)")
    ap.add_argument("--offset_mm", type=float, help="calibrate: the duck's back centre to the right of the dock's centre line, "
                                                    "as you face the dock (mm; left is negative)")
    ap.add_argument("--rest_s", type=float, default=60.0, help="the rest after docking (s; cycle: then it undocks; dock: until Ctrl-C unless given)")
    ap.add_argument("--strategy", default=routine.ustr.RECOMMENDED, help="the undocking schedule (undock_strategies.py)")
    a = ap.parse_args(); a.rest_s_given = "--rest_s" in sys.argv
    P = load_params(a.settings)
    if a.rise_v is None: a.rise_v = getattr(P, "rise_v", 0.08)
    if a.command == "setup": return setup(a)
    if a.command == "calibrate":
        if a.offset_mm is None: raise SystemExit("calibrate needs --offset_mm (see dryrun)")
        s = json.load(open(a.settings)) if os.path.exists(a.settings) else {}
        old = s.get("yaim", routine.Params.yaim); s["yaim"] = round(old - a.offset_mm, 1)
        os.makedirs(os.path.dirname(a.settings), exist_ok=True); json.dump(s, open(a.settings, "w"), indent=1)
        print(f"aim {old:.1f} -> {s['yaim']:.1f} mm (dock frame y), in {a.settings}")
        return
    if a.command == "tag": return tag(a)
    robot = connect(a)
    try:
        if a.command in ("dryrun", "dock", "cycle"):
            o = run_dock(robot, P, dry=a.command == "dryrun")
            if a.command == "dryrun":
                at = robot.marks.get('after_turn'); at = None if at is None else tuple(round(float(v), 1) for v in at)
                print(f"Sitting where it would back in from. The turn ended at {at} (x, y mm, yaw deg; "
                      "y from the odometry, so only a guide). Measure the duck's back centre from the dock's centre line, "
                      "then: python microdock.py calibrate --offset_mm X  (to the right as you face the dock is positive)")
                return
            print(f"docked: the battery's voltage rose by {a.rise_v} V" if o["ok"] else
                  "no charging seen: check the duck sits on the adapter (or the battery may be full)", flush=True)
            # rest on the docking policy at a zero twist: left to the runtime's sit/stand, the simulation's duck lost the
            # connection in half the runs within 30 s (README)
            rest_s = a.rest_s if (a.command == "cycle" or a.rest_s_given) else float("inf"); k = 0
            try:
                while k < rest_s*50:
                    robot.command(); robot.step("rest"); k += 1
                    if k % 500 == 0: print(f"resting {k/50:.0f} s, battery {robot.battery().get('volts')} V", flush=True)
            except KeyboardInterrupt:
                print("stopped resting: the runtime's sit/stand holds the seat now"); return
        if a.command in ("undock", "cycle"):
            if a.command == "undock": robot.yaw_off = robot.yaw_off if robot.yaw_off is not None else _heading_from_rest(robot)
            o = routine.undock(robot, a.strategy, P)
            print(f"undocked: the schedule ran {o['scoot_steps']/50:.1f} s, then the stand and the walk off")
    finally:
        robot.close()


def _heading_from_rest(robot):
    """Undocking without having docked in this run: the heading at rest is the back-in heading (0 in the dock's frame)."""
    s = robot.stream.latest
    return mr.wrap(0.0 - mr.quat_yaw(s["imu"]["quat"]))


if __name__ == "__main__":
    main()
