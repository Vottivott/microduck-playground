"""Probe the walk policy's response to small twists in the dock scene: swing_trials' setup, with routine.dock replaced
by a probe. Usage: walk_probe.py [swing_trials args...] (with --routine). Prints per command: moved (body frame mm), turned (deg)."""
import sys, os, math, json
REPO = os.environ["REPO"]; sys.path.insert(0, os.path.join(REPO, "hardware/microdock-v3/routine")); sys.path.insert(0, os.path.join(REPO, "hardware/microdock-v3/sim"))
import routine
CMDS = json.loads(os.environ.get("PROBE_CMDS", "[[0,0.12,0],[0,0.2,0],[0,0.3,0],[0,-0.2,0],[0.1,0,0],[0.15,0,0],[0,0,0.3],[0,0,0.5],[0,0,-0.5]]"))
def probe(robot, P):
    robot.use("walk")
    for _ in range(60): robot.command(); robot.step("look")
    for c in CMDS:
        x0, y0, yaw0 = robot.X(), robot.Y(), robot.dg.yaw_deg(robot.data)
        for _ in range(150): robot.command(*c); robot.step("probe")
        x1, y1, yaw1 = robot.X(), robot.Y(), robot.dg.yaw_deg(robot.data)
        a = math.radians(yaw0); dx, dy = x1 - x0, y1 - y0
        fwd, left = dx*math.cos(a) + dy*math.sin(a), -dx*math.sin(a) + dy*math.cos(a)
        print(f"PROBE cmd {c}: forward {fwd:6.1f} mm, left {left:6.1f} mm, turned {routine.wrap(yaw1 - yaw0):6.1f} deg in 3 s", flush=True)
        for _ in range(50): robot.command(); robot.step("probe")
    for k in ("at_stop", "after_turn", "after_sit"): robot.mark(k)
    return dict(ok=False, con_step=None, steps=0)
routine.dock = probe
sys.argv = [sys.argv[0]] + sys.argv[1:]
import swing_trials; swing_trials.main()
