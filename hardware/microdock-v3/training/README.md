# The trained undocking: `hood_undock`

`../policy/hood_undock.onnx` gets a seated Microduck out of the MicroDock v3: it scoots forward against the magnet that
holds the USB-C tip in the duck's port. It is version 2 of
[microduck-undock](https://huggingface.co/HannesVonEssen/microduck-undock), the same policy as `policy.onnx` there.

Version 1 stayed stuck on a community member's printed dock. Version 2 was retrained for stronger magnets and for the
runtime's servo current limit, and it got that Microduck off the dock.

It is an ordinary member of the policy family, run as a skill:
- **Inputs:** the 61D observation (48 proprioception + the 13D command block). The twist slot is `[vx, vy, wz]`; the
  undocking commands vx 0.05 m/s for 4 s. The head pose and body pose slots are zero, as the runtime runs a skill.
- **Outputs:** 14 actions on the BAM XL330 model, at 50 Hz, made into targets by the runtime's rules (below).
- **Hand-over:** it starts from the seat the official `alpha_sitstand` sits the duck in, and hands back to it.

## The environment

The task `Mjlab-UndockHood-Flat-MicroDuck` ([`microduck_undock_hood_env_cfg.py`](microduck_undock_hood_env_cfg.py),
[`undock_hood.py`](undock_hood.py)) is the butt walk of the [scoot policies](../../microdock-v2/training) with the
MicroDock v3 in every env:

- **The dock as built:** the egg's static parts, and the hood hanging on its six joints as the CPU simulation
  (`../sim`) has them: the sideways and lift slides on their springs and stops, back/out and the three tilts as soft
  joint equalities. The contact geometry is the funnel's and the hood's meshes, the v3 pair's 1.71 mm socket and the
  adapter's face. `export_dock.py` cuts it from the CPU simulation's own compiled scene (see
  [below](#the-dock-and-the-docked-states)).
- **The magnet:** it pulls the tip to the adapter's face every physics step, at the face's four corners, each by its
  own gap, so a tilted tip peels off. Its pull at contact is drawn per episode from the curriculum's range
  (`MICRODUCK_UH_F`, `iteration:lo-hi,...` in newtons) and halves at d50, 0.3-1.0 mm out. The cable pulls the hood
  toward its rest.
- **Docked starts:** 60 % of the episodes start docked, from `spawns_v3.npz`: 200 docked states from the routine
  docking in the CPU simulation. In 58 of them the tip sits fully in the socket, less than 0.5 mm from the face. The
  other episodes scoot freely in front of the dock.
- **Command:** a forward scoot at vx 0.04-0.08 m/s with the head command zero.
- **Rewards added:** `hood_progress` pays for the tip coming out of the socket and away (potential-based, per mm).
  `hood_strain` charges for pushing the hood off its stage. Once free, the butt walk's tracking pays for the scoot.
- **The critic** gets the released critic's three undocking inputs (docked, pull, gap), so `scoot_undock`'s checkpoint
  loads.
- **The runtime's targets** ([`robotd_action.py`](robotd_action.py), `MICRODUCK_UH_ROBOTD=1`): the actions scaled by
  7.4 V over the battery's voltage, a low-pass on the targets (head 0.5, legs 0.7), and the first targets seeded from
  the pose held. robotd does the same to every skill.

Three options came with version 2:
- **`MICRODUCK_UH_CAP`, `MICRODUCK_UH_CAP_PROB`:** robotd sets a 1000 mA current limit on every servo, and ROBOTIS's
  impact guard firmware enforces it in position control. This share of the episodes runs BAM's XL330 model with that
  limit (at stall, 0.37 N·m instead of 0.96), the rest with none.
- **`MICRODUCK_UH_SEATED_PROB`:** this share of the docked episodes starts from the 58 fully seated states. There the
  full magnet pulls, and the socket's rim stops the tip from tilting out. They are also how a duck sits while it
  charges.
- **`MICRODUCK_UH_RATE_SCALE`:** multiplies the action-rate cost and every stage of its curriculum.

The docstring of `microduck_undock_hood_env_cfg.py` lists the rest of the options.

## Train it

Apply `undock_hood.patch` to a checkout of microduck_rl at `bae39f59`. It adds:
- the task, its environment and the runtime's targets (readable here as `undock_hood.py`,
  `microduck_undock_hood_env_cfg.py` and `robotd_action.py`);
- the dock: `robot/microduck/dock_v3/` (`dock.xml`, `robot_extra.json`, `dock_meta.json` and `spawns_v3.npz`, also
  here);
- the butt walk it builds on, as in [`../../microdock-v2/training`](../../microdock-v2/training);
- the current limit: `max_current` on the BAM actuator (`actuator/friction_dr_bam.py`) and
  `mdp.randomize_current_cap`;
- the tests.

The three starting checkpoints are on the Hub, in
[`training/`](https://huggingface.co/HannesVonEssen/microduck-undock/tree/main/training).
[`train_stages.sh`](train_stages.sh) runs one stage per call, with its settings.

```bash
git clone https://github.com/pollen-robotics/microduck_rl && cd microduck_rl
git checkout bae39f59 && git apply /path/to/hardware/microdock-v3/training/undock_hood.patch
hf download HannesVonEssen/microduck-undock --include "training/*" --local-dir undock
T=/path/to/hardware/microdock-v3/training/train_stages.sh
ENVS=64 ITERS=5 START=undock/training/scoot_undock_1100.pt $T v1      # smoke test
START=undock/training/scoot_undock_1100.pt $T v1
START=undock/training/v1_2300.pt $T s2
START=undock/training/s2_3000.pt $T s3
$T export logs/rsl_rl/microduck_undock_hood/<run>_s3/model_3999.pt hood_undock.onnx
```

Each stage can start from the previous stage's checkpoint of your own run instead.

## How it was trained

Three fine-tunes, each with 4096 environments on one A40, 3.5 to 6 s an iteration. Each checkpoint was picked with the
CPU simulation (`eval_check.sh`, below).

1. **Version 1:** 1500 iterations from the released `scoot_undock` (its iteration 1100), in the hood. The magnet grew
   from 2-4 N to 2-8 N by iteration 1700. An L1 cost on the turn-rate error (`MICRODUCK_BW_YAW_L1=1.0`) kept the
   heading. Version 1 is iteration 2300.
2. **Stage 2:** from version 1, the magnet grew to 2-16 N by iteration 3000, and half the episodes ran with the
   current limit. That run went on to 3499; the next stage started from its iteration 3000. Under the current limit
   at 12-18 N, stage 2 still left 59 docked states stuck: all 58 fully seated ones, and one more.
3. **Version 2:** from stage 2's iteration 3000, 1000 iterations with 80 % of the docked starts fully seated, the
   magnet at 4-12 N (4-14 N from iteration 3150 and 4-16 N from 3300), the current limit in half the episodes, and the
   action-rate cost doubled. Version 2 is its last iteration, 3999.

## Check it in the CPU simulation

The checks run `../sim/swing_trials.py`. Set up its environment first: [`../sim/strategy_env.sh`](../sim/strategy_env.sh)
says what to set. That is the robot model, the official policies at revision `665ae4eb`, and Python with MuJoCo.

`eval_check.sh ONNX OUTDIR` undocks as the runtime runs it: 4 s at 5 cm/s, 1.5 s paused on the sit/stand's seat, then
stand up and walk off. It starts from the 200 docked states, at seven magnets and two current limits. "As shipped" is
the XL330's own limit; "1000 mA" is robotd's. Each cell gives how many got off the magnet within the 4 s, then how many
of those stood up and walked off:

| magnet | version 1, as shipped | **version 2, as shipped** | version 1, 1000 mA | **version 2, 1000 mA** |
|---|---|---|---|---|
| 4.07 N (the v3 pair) | 200, 200 | **200, 196** | 200, 145 | **200, 132** |
| 6 N, slowly fading (d50 1 mm) | 200, 200 | **200, 200** | 200, 145 | **200, 154** |
| 8 N | 200, 200 | **200, 200** | 177, 125 | **200, 158** |
| 10 N | 200, 200 | **200, 200** | 141, 89 | **200, 157** |
| 12 N | 179, 179 | **200, 200** | 141, 104 | **200, 147** |
| 15 N | 141, 141 | **200, 200** | 141, 105 | **200, 139** |
| 18 N | 140, 140 | **198, 198** | 141, 111 | **142, 103** |

At 1000 mA, the official sit/stand and walk often fail to stand the duck up and walk it off in this simulation, even
after a clean release. Real Microducks walk at that limit, so BAM's limit is likely harsher than the firmware's. The
undocking itself is the first number.

`eval_robust.sh ONNX OUTDIR` runs the same undocking under changes the training randomizes or doesn't model, from 100
docked states each. It got off the magnet in all 1200 runs:

| stood up and walked off | 4.07 N | 8 N |
|---|---|---|
| seat friction 0.25 | 98 | 100 |
| seat friction 0.7 | 99 | 100 |
| battery at 7.0 V | 100 | 98 |
| battery at 8.2 V | 100 | 100 |
| the gears' backlash | 100 | 100 |
| a fast-fading magnet (d50 0.3 mm) | 92 | 97 |

`eval_routine.sh ONNX OUTDIR` runs the whole routine ([`../routine`](../routine)) under the runtime's rules: it docks
from a wide start, rests, undocks, stands up and walks off. Of 120 starts, 119 docked, all 119 got off the magnet, and
118 walked off.

`eval_check.sh`, `eval_robust.sh` and `eval_routine.sh` also take `schedule` in place of the ONNX. That runs the
released `scoot_undock` on the open-loop schedule the routine used before. `summ_check.py` and `summ_robust.py` make the
tables.

## The dock and the docked states

The patch has the dock's data already. For a changed dock, make it again from the CPU simulation:

1. **A docking, saved:** the routine docks the v3 pair once (seed 513) and saves the run with its dock's parameters.

   ```bash
   source hardware/microdock-v3/sim/strategy_env.sh && cd $REPO
   $PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT ${G[GBC17]} --mag_model real --mag 4.07 \
     --mag_d50 0.6 --seeds 513 --n 1 --out_mm 1000 --routine --routine_params robot --runtime all --routine_set hold=4.0 \
     --strategy=start=7,scoot=20,a_nod=0.3:1.0,neck=-0.39,ramp=0.5,rock=0.5:1.0:-0.08,vx=0.08,final=3:0.05,still=1.5 \
     --save run513.pkl
   ```

2. **The dock:** `python export_dock.py run513.pkl OUT_DIR` writes `dock.xml`, `robot_extra.json` and
   `dock_meta.json` into the patch's `robot/microduck/dock_v3/`.
3. **The docked states:** `make_spawns.sh` docks 200 times (seeds 1001 to 1200) with the robot's settings under the
   runtime's rules, holding 2 s. `python make_spawns.py` then writes `spawns_v3.npz` from their last frames.

These are simulation results: version 2 has undocked one real Microduck, on one printed dock. If you try it, the
[Hub page](https://huggingface.co/HannesVonEssen/microduck-undock) says how to install it and how to share how it went.
