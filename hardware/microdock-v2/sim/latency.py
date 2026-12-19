"""The training's latencies for the docking simulation.

The scoot policies were trained with mjlab's actuator delay (servo targets 3 to 6 physics steps late, resampled
every physics step), the joint velocities one control step late and the IMU (gyro, gravity) zero to one step late. The
simulation's control loop (docking.step_control) has none, and the undocking policy only breaks free of the magnet with
them: it pushes in the rhythm the delays set. enable() swaps in a delayed control loop and delayed observations (the
IMU always one step late):
- official: the official policies' phases (walk, turn, sit, stand);
- scoot: the scoot policies' phases (backing in, scooting out).
Call it after docking_seated.make(). The real robot's latency has not been measured.
"""
import numpy as np, mujoco
import docking_seated as ds
dg, dk = ds.dg, ds.dk
LAG = (3, 7)                                           # servo targets LAG[0] to LAG[1] - 1 physics steps late (the training's)
RUNTIME = None
# Microduck's runtime's rules for every policy's targets (robotd 0a42f5e, control.rs): None = off, or dict(volts=...):
# action scale 0.9 on the walk, 1.0 otherwise; times nominal_v / volts (voltage_adapt, on by default); then a low-pass
# on the targets, head 0.5 and legs 0.7 (new x alpha + previous x (1 - alpha)).
HEAD = [5, 6, 7, 8]


def enable(pol, bc, seed=0, official=True, scoot=True):
    """official / scoot: delay the official policies' phases / the scoot policies'. Returns a function that clears the
    delay lines (docking.reset calls it too)."""
    rng = np.random.default_rng(seed); tq = [bc.q_target.copy()]*8; hist = []
    orig = pol.get_observations
    def on():
        return scoot if pol.ort_session is getattr(pol, "dock_session", None) or getattr(pol, "undock_session", None) is pol.ort_session else official
    def delayed():                                     # the IMU (0:6) and the joint velocities (20:34) one control step late
        o = orig(); hist.append(o.copy()); del hist[:-2]; o = o.copy()
        if on(): o[0:6] = hist[0][0:6]; o[20:34] = hist[0][20:34]
        return o
    pol.get_observations = delayed
    prev = [None]
    def step_control(model, data, bam_ctrl, pol_, frame_cb=None):
        pol_.update_behavior(0.02)
        a = pol_.infer()
        if RUNTIME is None:
            tgt = pol_.default_pose + a*pol_.action_scale
        else:
            R = RUNTIME; scale = R.get("walk_scale", 0.9) if pol_.ort_session is pol_.walking_session else 1.0
            if R.get("volts"): scale *= R.get("nominal_v", 7.4)/min(9.5, max(6.0, R["volts"]))
            tgt = pol_.default_pose + a*scale
            if prev[0] is not None:
                legs = [i for i in range(len(tgt)) if i not in HEAD]
                tgt[HEAD] = R.get("head_lp", 0.5)*tgt[HEAD] + (1 - R.get("head_lp", 0.5))*prev[0][HEAD]
                tgt[legs] = R.get("legs_lp", 0.7)*tgt[legs] + (1 - R.get("legs_lp", 0.7))*prev[0][legs]
            prev[0] = tgt.copy()
        for k in range(4):                             # four physics steps per control step; targets 3-6 steps late
            if not tq: tq[:] = [tgt.copy()]*8           # after reset_hook(backfill=True): the first new target fills the line
            tq.append(tgt.copy()); del tq[:-8]
            bam_ctrl.q_target[:] = tq[max(0, len(tq) - 1 - int(rng.integers(*LAG)))] if on() else tgt
            bam_ctrl.update(); mujoco.mj_step(model, data)
            if frame_cb: frame_cb(k)
    def reset_hook(backfill=False, anchor=None):
        """Clear the delay lines; backfill: fill the targets' line with the next new target (mjlab's DelayBuffer after a
        reset), not the actuators' current one; anchor: the runtime's low-pass starts from these targets (robotd's
        seed_from_pose: the pose held), else its first targets go out unfiltered."""
        tq[:] = [] if backfill else [bc.q_target.copy()]*8; hist.clear(); prev[0] = None if anchor is None else np.array(anchor, dtype=float)
    dg.step_control = step_control
    _reset = dg.reset
    def reset(*a, **k):
        _reset(*a, **k); reset_hook()
    dg.reset = reset
    return reset_hook
