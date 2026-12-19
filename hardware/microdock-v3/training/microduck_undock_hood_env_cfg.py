"""Undocking from the MicroDock v3 egg dock as it is built (tasks/undock_hood.py): the butt walk (the task of the released
scoot_undock, its recipe's options from the environment as for that run) with the dock in every env: the hood hanging
on its springs, the v3 pair's socket and face, the corner magnet every physics step and the cable on the hood.

- HOOD_PROB of the episodes start docked, from the CPU simulation's docked states, scooting forward at a random vx
  (HOOD_VX) with the head command zero, as the runtime runs a skill; the rest scoot freely in front of the dock.
- Each episode's magnet: its pull at contact from the curriculum's stage (HOOD_F_STAGES, by iteration), halving at d50
  (HOOD_D50 mm).
- Rewards added: hood_progress (the tip out of the socket and away, potential-based, per mm) and hood_strain (the hood
  pushed off its stage). The butt walk's tracking pays the scoot once free.
- The critic gets the released critic's three undocking inputs (docked, pull, gap), so the released checkpoint loads.
- The joint targets as Microduck's runtime makes them (ROBOTD, default on; robotd_action.py): voltage_adapt, the
  head 0.5 / legs 0.7 low-pass and seed_from_pose, as the undocking skill will run.
- Optionally the runtime's servo current limit (CAP, A; off by default): robotd sets 1000 mA on every servo, which only
  ROBOTIS's impact guard firmware enforces in position control, so CAP_PROB of the episodes run capped and the rest
  without a limit (mdp.randomize_current_cap).

Environment (MICRODUCK_UH_*): PROB, F ("it:lo-hi,..."), D50 ("lo,hi"), VX ("lo,hi"), PROGRESS, STRAIN, NCONMAX, ROBOTD (1/0),
FIXED_SPAWN (1: env i from docked state i mod N, no noise), CAP (A, 0 = off), CAP_PROB, SEATED_PROB (the share of docked
episodes from the fully seated states, undock_hood._SEATED), RATE_SCALE (multiplies the action-rate cost and its curriculum).
"""
import os
from copy import deepcopy
from dataclasses import fields, replace

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import undock_hood as uh
from mjlab_microduck.tasks.robotd_action import RobotdJointPositionActionCfg
from mjlab_microduck.tasks.microduck_butt_walk_env_cfg import MicroduckButtWalkRlCfg, make_microduck_butt_walk_env_cfg

HOOD_PROB = float(os.environ.get("MICRODUCK_UH_PROB", "0.6"))
HOOD_F_STAGES = [(int(it), tuple(float(v) for v in rng.split("-"))) for it, rng in
                 (s.split(":") for s in os.environ.get("MICRODUCK_UH_F", "0:2-4,1300:2-5,1500:2-6.5,1700:2-8").split(","))]
HOOD_D50 = tuple(float(v) for v in os.environ.get("MICRODUCK_UH_D50", "0.3,1.0").split(","))
HOOD_VX = tuple(float(v) for v in os.environ.get("MICRODUCK_UH_VX", "0.04,0.08").split(","))
PROGRESS_W = float(os.environ.get("MICRODUCK_UH_PROGRESS", "0.5"))
STRAIN_W = float(os.environ.get("MICRODUCK_UH_STRAIN", "-0.5"))
NCONMAX = int(os.environ.get("MICRODUCK_UH_NCONMAX", "300"))
ROBOTD = os.environ.get("MICRODUCK_UH_ROBOTD", "1") == "1"
FIXED_SPAWN = os.environ.get("MICRODUCK_UH_FIXED_SPAWN", "0") == "1"
CURRENT_CAP_A = float(os.environ.get("MICRODUCK_UH_CAP", "0"))
CURRENT_CAP_PROB = float(os.environ.get("MICRODUCK_UH_CAP_PROB", "0.5"))
SEATED_PROB = float(os.environ.get("MICRODUCK_UH_SEATED_PROB", "0"))
RATE_SCALE = float(os.environ.get("MICRODUCK_UH_RATE_SCALE", "1"))


def make_microduck_undock_hood_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_butt_walk_env_cfg(play=play, rough=rough)
    robot = cfg.scene.entities["robot"]; base_fn = robot.spec_fn
    # the robot first: the seated resets write its free joint at qpos 0..6
    cfg.scene.entities = {"robot": replace(robot, spec_fn=lambda: uh.add_dock_parts(base_fn())),
                          "dock": EntityCfg(spec_fn=uh.dock_spec)}
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, NCONMAX)
    if ROBOTD:                                       # the targets as robotd makes them (robotd_action.py)
        jp = cfg.actions["joint_pos"]
        cfg.actions["joint_pos"] = RobotdJointPositionActionCfg(**{f.name: getattr(jp, f.name) for f in fields(jp) if f.init})
    cfg.actions["hood_magnet"] = uh.HoodMagnetActionCfg()
    cfg.events["hood_reset"] = EventTermCfg(
        mode="reset", func=uh.hood_reset,
        params={"prob": HOOD_PROB, "f0_range": HOOD_F_STAGES[0][1], "d50_range": HOOD_D50, "vx_range": HOOD_VX, "fixed_spawn": FIXED_SPAWN,
                "seated_prob": SEATED_PROB},
    )
    cfg.events["hood_command"] = EventTermCfg(mode="step", func=uh.hood_command)
    if RATE_SCALE != 1.0:                            # smoother: the action-rate cost and every stage of its curriculum
        cfg.rewards["action_rate_l2"].weight *= RATE_SCALE
        if "action_rate_weight" in cfg.curriculum:
            term = cfg.curriculum["action_rate_weight"]
            term.params["weight_stages"] = [dict(st, weight=st["weight"]*RATE_SCALE) for st in term.params["weight_stages"]]
    if CURRENT_CAP_A > 0:
        cfg.events["current_cap"] = EventTermCfg(mode="reset", func=microduck_mdp.randomize_current_cap,
                                                 params={"cap_a": CURRENT_CAP_A, "cap_prob": CURRENT_CAP_PROB})
    cfg.rewards["hood_progress"] = RewardTermCfg(func=uh.hood_progress, weight=PROGRESS_W)
    cfg.rewards["hood_strain"] = RewardTermCfg(func=uh.hood_strain, weight=STRAIN_W)
    cfg.observations["critic"].terms["undock"] = ObservationTermCfg(func=uh.hood_critic_obs)
    cfg.curriculum["hood_magnet"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={"event_name": "hood_reset",
                "param_stages": [{"step": it*24, "params": {"f0_range": rng}} for it, rng in HOOD_F_STAGES]},
    )
    return cfg


MicroduckUndockHoodRlCfg = deepcopy(MicroduckButtWalkRlCfg)
MicroduckUndockHoodRlCfg.experiment_name = "microduck_undock_hood"
MicroduckUndockHoodRlCfg.run_name = "microduck_undock_hood"
