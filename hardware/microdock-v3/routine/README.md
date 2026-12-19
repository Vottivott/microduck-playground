# MicroDock's routine

Dock, rest, undock: the sequence the simulation runs, written once against a small robot interface, so that the same
code runs in the simulation and on a Microduck.

- [`routine.py`](routine.py): `dock(robot)` and `undock(robot, schedule)`, the robot interface documented at the top,
  and `Params`, the settings for the robot. The undocking schedules are `../sim/undock_strategies.py`'s.
- [`sim_robot.py`](sim_robot.py): the interface on the CPU simulation's duck, with the runtime's rules when asked.
- [`microduck_robot.py`](microduck_robot.py): the interface on a Microduck, through its runtime (robotd and mediad).
- [`microdock.py`](microdock.py): the command line for the robot: `setup`, `tag`, `dryrun`, `calibrate`, `dock`,
  `undock`, `cycle`.
- [`fake_runtime.py`](fake_runtime.py): a stand-in for the runtime, to run `microdock.py` without a robot.
- [`checks/`](checks/): the scripts and results behind the numbers below.

The routine has not run on a robot yet (December 2026). The trained undocking it can use has: version 2 of
[microduck-undock](https://huggingface.co/HannesVonEssen/microduck-undock) got a community member's Microduck off
their printed dock.

## What it does

1. **Walk to the dock:** walk the dock's axis by the tag (the official walk) to 200 mm out, and stop. More than 12 mm
   off the axis: back off facing the dock, and come in again (three tries in all).
2. **Turn:** turn in place, always counterclockwise, 6.6° past square, because the sit turns it back.
3. **Sit:** the official sit/stand, until still and at least 2 s.
4. **Back in:** `scoot_dock`, at 5 cm/s, holding the heading, until charging shows or 12 s pass.
5. **Rest:** on `scoot_dock` at a zero twist.
6. **Undock:** `scoot_undock` on the open-loop schedule (`RECOMMENDED`), then 1.5 s still (or the trained `hood_undock`:
   [below](#the-trained-undocking-hood_undock)).
7. **Walk off:** stand up (the runtime's 1 s rise), and walk off at 0.3 m/s.

## Same as the simulation

`swing_trials.py --routine` docks and undocks through this code. With `--routine_params legacy` (the default) it uses the
older trials' settings, and its results match the old code paths bit for bit:

- the goobay with a flat face, the released undocking;
- the v3 pair's 1.71 mm cup at 4.07 N, the open-loop schedule, as on the robot.

`--routine_params robot` uses `routine.Params`, the robot's.

## On today's runtime

The runtime (pollen-robotics/microduck 0a42f5e) runs policies differently from the simulation. `--runtime all` makes the
simulation do the same:

- **Seated policies only as skills.** Each run lasts 0.5 s (the skill's `--hold`) and keeps one twist, given when it
  starts. The head inputs are zero. Between runs the sit/stand holds the seat for at least a tick (`--runtime_cfg gap=N`
  for more).
- **Every policy's targets:**
  - the walk's action scaled by 0.9;
  - everything scaled by 7.4 V over the battery's voltage;
  - a low-pass on the targets (head 0.5, legs 0.7).
- **Timing:** seated skills only 2 s after the sit, and the rise takes 1 s before the walk.

Three cells (the v3 pair at 4.07 N fading over 0.3, 0.6 and 1.0 mm), 30 starts each, the open-loop schedule:

| | docked | out of the dock | walked off |
|---|---|---|---|
| as trained, the older settings | 87/90 | 87 | 68 |
| runtime's rules, the older settings | 54 | 51 | 51 |
| runtime's rules, the robot's settings | 90 | 88 | 87 |
| the same, 4 ticks between skill runs | 89 | 89 | 89 |
| as trained, the robot's settings | 90 | 89 | 79 |

- **Backing in and undocking work under the runtime's rules,** even with the head zeroed: from the same docked states,
  out 83 of 87, walked off 84.
- **What broke docking:** the turn in place. Under the runtime's low-pass it drifted 20 mm further sideways, past what
  the hood catches (about ±25 mm).
- **The fixes:** always turning counterclockwise, aiming straight down the axis (`yaim = 0`), and a 100 mm lookahead.

## The turn, and the aim to calibrate

Turning the same way every time makes the turn's sideways drift repeatable (sd 4 to 6 mm). Its size depends on the walk:

| walk (30 starts each) | counterclockwise | clockwise |
|---|---|---|
| as trained | -2 mm | +34 mm |
| runtime's rules | -11 mm | +60 mm |
| with gear backlash (as velstand was trained) | -26 mm | +92 mm |
| backlash and the runtime's rules | -43 mm | +126 mm |

- **The direction:** counterclockwise drifts least on every one, so the routine turns that way.
- **The aim:** where to aim (`yaim`) can't come from the simulation. With backlash and the runtime's rules, aiming at 0
  docked 12 of 30; aiming 30 mm the other way docked 30 of 30.
- **Calibrating it:** `microdock.py dryrun` walks up, turns, sits and stops. Measure the duck's back centre from the
  dock's centre line, then `microdock.py calibrate --offset_mm X`; X is positive to the right as you face the dock.

## Other things the simulation showed

- **Small commands.** From standing still, this simulation's walk barely moves for small commands, with or without
  backlash:
  - forward below 0.3 m/s (with backlash, below 0.2);
  - backward above -0.4 m/s;
  - sideways up to 0.3 m/s;
  - turning up to 0.5 rad/s.

  So the routine makes no small corrections at the stop, and backs off at -0.4 m/s. Pollen's twin, on plain position
  servos, walks at 0.15 m/s. On the robot: to be seen.
- **The re-approach.** With starts spread wider (330 to 530 mm out, up to 80 mm off the axis, turned up to 24°), it
  docked 30 of 30 (one try: 30) and, with backlash, 29 of 30 (one try: 23).
- **Rest on the docking policy, not the seat.** Left to the runtime's sit/stand for 30 s, the connection broke for
  seconds in 15 of 30 runs and stayed broken in 3. On `scoot_dock` at a zero twist: 30 of 30, and no drops beyond a
  few at the moment of docking.
- **Seeing the connection late is harmless.** If it shows 2 s late, or never (12 s of pushing), all 30 of 30 stay
  connected.

## On the robot

The robot can't sense USB power: its USB-C port only charges the battery, and the runtime reports only the battery's
voltage, about once a second. `connected()` is that voltage risen 0.08 V above its level before backing in, for a
second. 0.08 V is a guess: the log records the voltage, so the first dockings
will set it (`--rise_v`).

1. **Once:** `python microdock.py setup` prints the two `robotctl policy add` commands for the skills, and the ssh
   tunnel. `scoot_undock.onnx` is `../../microdock-v2/policy/scoot_undock.onnx`, copied to the robot. The client needs
   Python with numpy and opencv-python.
2. **The tag:** `microdock.py tag` prints where the duck is in the dock's frame. Check it with a tape measure.
3. **The aim:** `microdock.py dryrun`, then `microdock.py calibrate --offset_mm X`. The settings live in
   `~/.config/microdock/routine.json`, under `routine.Params`' names.
4. **Then:** `microdock.py dock` (rests until Ctrl-C), `microdock.py undock`, or `microdock.py cycle --rest_s S`. Every
   step and sighting goes to a JSON-lines log.

The duck starts standing, driving (Start pressed on the pad), and facing the dock from 30 to 60 cm away.
`microdock.py` never sends `robot.enable`, because enabling a seated duck makes it stand up.

**The tag.** The dock's tag36h11 #0 is OpenCV's #0 turned 180°; the client allows for that.
- **Turn badly measured.** A 45 mm tag seen nearly head-on gives its place well and its turn badly. Per frame in the
  fake, sideways errors are 0.2, 1.5, 8 and 17 mm with the trunk 22, 30, 40 and 60 cm from the board.
- **How the client copes:** it takes the heading from the IMU, offset by the sightings (weighted to the close ones),
  and the place from where the tag is in the picture. At the stop the fake's estimate is within about 2 mm and 1°.

To be seen on the robot:
- how far the walk coasts at the stop (the fake coasted 50 to 75 mm);
- the camera's frame rate over ssh, since a frame is 1.8 MB;
- the voltage rise;
- whether the scoot policies behave under the runtime's target low-pass, as they did in the emulation.

## The trained undocking (`hood_undock`)

`../policy/hood_undock.onnx` is version 2 of [microduck-undock](https://huggingface.co/HannesVonEssen/microduck-undock),
an undocking skill trained in a simulation of this dock (the hood on its springs, the v3 pair's socket and magnet; the
mjlab task `Mjlab-UndockHood-Flat-MicroDuck`, fine-tuned from `scoot_undock`) under the runtime's target rules: the
low-pass, the voltage scaling, a skill starting from the pose it holds. How it was trained, and how to train it again:
[`../training`](../training). It starts with one decisive stroke straight out: in the simulation the tip is off after
0.1 to 0.3 s, so 4 s of scooting is plenty.

In `swing_trials.py`, from the same 200 docked states: how many got off the magnet, and how many then stood up and
walked off.

| magnet | `scoot_undock` on `RECOMMENDED` | `hood_undock`, 4 s at 5 cm/s |
|---|---|---|
| 4.07 N (the v3 pair) | 199, 199 | 200, 196 |
| 6 N, slow fade (d50 1 mm) | 143, 143 | 200, 200 |
| 8 N | 139, 139 | 200, 200 |

Up to 15 N, and with the servos at robotd's 1000 mA current limit too, it got off the magnet from all 200 (see
[`../training`](../training)).

With the seat's friction at 0.25 and 0.7, the battery at 7.0 and 8.2 V, the gears' backlash or a fast fade, at 4 and 8
N, it got off the magnet in all 1200 runs, and stood up and walked off in 1184, against 978 for the schedule. It
presses on the hood less: the 90th percentile of the runs' peak contact force is 48-50 N against 132-172 N. The whole
routine, docking included: 119 of 120 starts docked, all 119 got off the magnet, and 118 walked off. **This routine has
not run it on a robot yet;** on its own, through `robotctl`, it got a community member's Microduck off their dock.

To try it:
1. Copy `../policy/hood_undock.onnx` to the robot and add it beside `scoot_undock`; `microdock.py setup` prints the line.
2. Put `"still_on": "seat"` in `~/.config/microdock/routine.json`: the pause before standing up on the sit/stand's seat.
   Paused on its own posture at a zero twist, 32 of version 1's 600 rises fell back; on the seat, none.
3. `microdock.py undock --undock_skill hood_undock --strategy vx=0.05,scoot=4,still=1.5` (or `cycle`, the same flags).
   First seated away from the dock, to see the stroke on its own; then docked.

## Without a robot

`fake_runtime.py --dir D --start X,Y,YAW` serves `D/robotd.sock` and `D/media.sock`. It is a kinematic duck that walks,
turns with a drift, sits, scoots in skill runs and docks. Its camera draws the dock's tag as printed, through the beta
camera's calibration and distortion.

`microdock.py dock`, `undock`, `cycle`, `dryrun` and `calibrate` all ran against it. All six starts docked, three of them
after the re-approach: (450, 10, 180), (380, -30, 170), (330, 0, 180), (400, 35, 165), (340, -60, 200),
(600, 70, 160). `checks/fake_compare.py LOG TRACK` lines the client's estimate up with the fake's truth.

## Checks

From `checks/`, with the environment of [`../sim/strategy_env.sh`](../sim/strategy_env.sh) (it says what to set: the
robot model, the official policies at the revision the routine was tuned on, and Python):

- **`rt_diag.sh LIST`:** docking alone, one variant per line of LIST, 30 starts. The lists are `rt_diag*.txt`; 3 and 4
  tried a sideways step at the stop, since removed.
- **Docking and undocking:** `../sim/strategy_screen.sh rt_strats.txt`, with
  `CELLS="GBC17_F4.07d0.3 GBC17_F4.07d0.6 GBC17_F4.07d1.0" SEEDS="$(seq 501 530)"` and, for the table's rows,
  `EXTRA="--out_mm 1000 --routine"` plus nothing (as trained, the older settings), `--runtime all`,
  `--routine_params robot --runtime all`, the same with `--runtime_cfg gap=4`, and `--routine_params robot`; the
  undocking from the same docked states is `--runtime undock`.
- **Tables:** `rt_drift.py ROOT LIST` (the turn's drift), `rt_table.py ROOT...` (docked, out, walked off).
- **`walk_probe.py`:** the walk's response to small commands.
- **Results:** `results/*.tar.xz`, the JSON of every run.
