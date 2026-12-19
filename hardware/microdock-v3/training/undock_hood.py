"""Undocking from the MicroDock v3 egg dock as it is built (the "undock hood" task).

The earlier undocking fine-tunes (undock_forces, undock_forces_cup) stood in for the hood with forces at the port: a
virtual hood that follows the duck. Fine-tuning in it made the policy worse in the CPU simulation, whose hood is a body
on springs with contacts. Here the dock is that body:

- the dock is an entity in every env (robot/microduck/dock_v3/dock.xml, cut from the CPU simulation's compiled scene by
  microduck-playground's hardware/microdock-v3/training/export_dock.py): the egg's static parts, and the hood hanging on its six joints (the sideways and lift
  slides on their springs and stops; back/out and the three tilts as soft joint equalities), with the funnel's and the
  hood's meshes, the cup and the face as contact geometry;
- the robot carries what the CPU simulation adds to it: the tip's two blocks, the back panel and the power button
  (add_dock_parts);
- the magnet pulls the tip to the adapter face every physics step (HoodMagnetAction, a 0-wide action term: mjlab calls
  apply_actions on every substep), at the face's four corners, each by its own gap (it peels), with the CPU simulation's
  centring, and the cable pulls the hood toward its rest;
- docked episodes start from the CPU simulation's own docked states (spawns_v3.npz: the routine docking the v3 pair).

The dock is fixed in the world at the origin (every env is its own world: the envs' origins don't matter), facing +x:
the board's face at x = 0, the duck docked at x ~ 85 mm facing +x (into the room).
"""
from __future__ import annotations

import json, math, os
from dataclasses import dataclass

import numpy as np
import torch
import mujoco

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

DOCK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot", "microduck", "dock_v3")
META = json.load(open(os.path.join(DOCK_DIR, "dock_meta.json")))
EXTRA = json.load(open(os.path.join(DOCK_DIR, "robot_extra.json")))
_SP = np.load(os.path.join(DOCK_DIR, "spawns_v3.npz"))
# The docked states with the magnetic tip fully seated in the adapter's 1.71 mm cup (tip_err x under 0.5 mm; the rest sit
# 1.25-2 mm proud): the magnet pulls at full strength and the cup blocks peeling, the hard and realistic (charging) case.
SEATED_TIP_MM = 0.5
_SEATED = np.flatnonzero(np.abs(_SP["tip_err"][:, 0]) < SEATED_TIP_MM)


def dock_spec() -> mujoco.MjSpec:
    """The dock entity (fixed base): its static parts and the hood on its joints."""
    return mujoco.MjSpec.from_file(os.path.join(DOCK_DIR, "dock.xml"))


def add_dock_parts(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """The robot as the CPU simulation docks it (dock.modify_robot, the recent units): the battery lowered by bat_drop (the
    duck sits on it; the room above it holds the USB-C port), the shells' copies on the hood-contact bit, the back panel,
    the power button and the tip's two blocks (massless; bit 4 meets the hood's cup and face; priority 1 as every robot
    collision geom there), and the tip_face site."""
    b = spec.body("trunk_base")
    moved: dict[str, list] = {}
    for mv in EXTRA.get("moved", []):
        moved.setdefault(mv["mesh"], []).append(mv["dpos"])
    for mesh, dps in moved.items():                       # the k-th geom with this mesh takes the k-th move
        gs = [g for g in b.geoms if g.meshname == mesh]
        assert len(gs) == len(dps), (mesh, len(gs), len(dps))
        for g, dp in zip(gs, dps):
            g.pos = [p + d for p, d in zip(g.pos, dp)]
    for g in EXTRA["geoms"]:
        kw = dict(name=g["name"] or f"{g['mesh']}_hood_contact", type=mujoco.mjtGeom(g["type"]), pos=g["pos"], quat=g["quat"],
                  contype=g["contype"], conaffinity=g["conaffinity"], condim=g["condim"], friction=g["friction"],
                  solref=g["solref"], solimp=g["solimp"], margin=g["margin"], gap=g["gap"], priority=g["priority"],
                  group=g.get("group", 0), rgba=g["rgba"], mass=0.0)
        if g.get("mesh"):                                 # a copy of the trunk's own mesh geom: its spec pose, as
            src = next(x for x in b.geoms if x.meshname == g["mesh"])   # modify_robot copies it (the compiled one is recentred)
            kw.update(meshname=g["mesh"], pos=list(src.pos), quat=list(src.quat))
        else: kw["size"] = g["size"]
        b.add_geom(**kw)
    s = EXTRA["sites"]["tip_face"]
    b.add_site(name="tip_face", pos=s["pos"], quat=s["quat"], size=[0.001, 0.001, 0.001])
    return spec


# ── Per-env state ───────────────────────────────────────────────────────────────────────────────────────────────────
def hood_state(env: ManagerBasedRlEnv) -> dict:
    st = getattr(env, "_hood", None)
    if st is None:
        n, d = env.num_envs, env.device
        z = lambda: torch.zeros(n, device=d)
        st = dict(docked=torch.zeros(n, dtype=torch.bool, device=d), f0=z(), d50=torch.full((n,), 0.6, device=d), vx=z(),
                  gap=z(), gap_rew=z(), fresh=torch.zeros(n, dtype=torch.bool, device=d),
                  free=torch.zeros(n, dtype=torch.bool, device=d), x0=z(), lat=torch.zeros(n, 2, device=d),
                  cable_pre=torch.zeros(n, 3, device=d))
        env._hood = st
    return st


def _geom(env: ManagerBasedRlEnv) -> dict:
    """Body indices, site offsets and qpos/qvel columns (resolved once)."""
    g = getattr(env, "_hood_geom", None)
    if g is None:
        robot, dock = env.scene["robot"], env.scene["dock"]
        dev, m = env.device, env.sim.mj_model
        g = dict(tb=int(robot.find_bodies("trunk_base")[0][0]), hb=int(dock.find_bodies("hood")[0][0]))
        for k in ("tip_face", "adapter_face", "cable_exit"):
            s = META["sites"][k]
            g[k] = torch.tensor(s["pos"], device=dev, dtype=torch.float32)
            assert np.allclose(s["quat"], (1, 0, 0, 0)), k                        # the sites are aligned with their bodies
        g["exit_rest"] = torch.tensor(META["cable"]["exit_rest"], device=dev, dtype=torch.float32)
        g["cable_pre"] = torch.tensor(META["cable"]["pre"], device=dev, dtype=torch.float32)
        names = [m.joint(j).name for j in range(m.njnt)]
        def col(name):
            j = next(i for i, nm in enumerate(names) if nm == name or nm.endswith("/" + name))
            return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        g["robot_q"] = {nm: col(nm) for nm in _SP["joint_names"].tolist()}
        g["hood_q"] = [col(nm) for nm in _SP["hood_names"].tolist()]
        fj = next(i for i, nm in enumerate(names) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
        assert int(m.jnt_qposadr[fj]) == 0, "the robot's free joint must be qpos 0..6 (the robot is the scene's first entity)"
        env._hood_geom = g
    return g


def tip_error(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The tip face relative to the adapter face in the hood's frame (mm), as dock.tip_error: x = the gap."""
    g = _geom(env); robot, dock = env.scene["robot"], env.scene["dock"]
    pt, qt = robot.data.body_link_pos_w[:, g["tb"]], robot.data.body_link_quat_w[:, g["tb"]]
    ph, qh = dock.data.body_link_pos_w[:, g["hb"]], dock.data.body_link_quat_w[:, g["hb"]]
    tip = pt + quat_apply(qt, g["tip_face"].expand_as(pt)); face = ph + quat_apply(qh, g["adapter_face"].expand_as(ph))
    return quat_apply_inverse(qh, tip - face)*1000.0


# ── The magnet (and the cable), every physics step ──────────────────────────────────────────────────────────────────
@dataclass(kw_only=True)
class HoodMagnetActionCfg(ActionTermCfg):
    """No policy output: the magnet between the tip and the adapter face and the cable on the hood, applied every
    physics step (the CPU simulation's swing_trials.real_magnet and swing.cable_force)."""
    entity_name: str = "robot"
    dock_name: str = "dock"

    def build(self, env: ManagerBasedRlEnv) -> "HoodMagnetAction":
        return HoodMagnetAction(self, env)


class HoodMagnetAction(ActionTerm):
    def __init__(self, cfg: HoodMagnetActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, 0, device=env.device)
        mg = META["magnet"]
        w, h = mg["face_w_mm"], mg["face_h_mm"]; iy, iz = mg["corner_in_mm"]
        self._corners = torch.tensor([[0.0, sy*(w/2 - iy)/1000.0, sz*(h/2 - iz)/1000.0] for sy in (-1, 1) for sz in (-1, 1)],
                                     device=env.device)
        self._cut, self._lat, self._kc = float(mg["cut_mm"]), float(mg["lat_mm"]), float(mg["k_center"])
        self._ck = float(META["cable"]["k"])

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        pass

    def apply_actions(self) -> None:
        env = self._env; st = hood_state(env); g = _geom(env)
        robot, dock = env.scene["robot"], env.scene["dock"]
        pt, qt = robot.data.body_link_pos_w[:, g["tb"]], robot.data.body_link_quat_w[:, g["tb"]]
        ph, qh = dock.data.body_link_pos_w[:, g["hb"]], dock.data.body_link_quat_w[:, g["hb"]]
        ct, ch = robot.data.body_com_pos_w[:, g["tb"]], dock.data.body_com_pos_w[:, g["hb"]]
        tip = pt + quat_apply(qt, g["tip_face"].expand_as(pt)); face = ph + quat_apply(qh, g["adapter_face"].expand_as(ph))
        e = quat_apply_inverse(qh, tip - face)*1000.0                              # mm, the hood's frame
        on = ((e[:, 0] > -4.0) & (e[:, 0] < self._cut) & (e[:, 1].abs() < self._lat + 2.0) & (e[:, 2].abs() < self._lat + 2.0)).float()
        a = st["d50"]/(math.sqrt(2.0) - 1.0)
        decay = lambda gap: (gap <= self._cut).float()/(1.0 + gap.clamp(min=0.0)/a)**2
        ax = quat_apply(qh, torch.tensor((1.0, 0.0, 0.0), device=env.device).expand_as(ph))   # the face's normal (out)
        f_t = torch.zeros_like(pt); m_t = torch.zeros_like(pt); f_h = torch.zeros_like(ph); m_h = torch.zeros_like(ph)
        for c in self._corners:
            pw = tip + quat_apply(qt, c.expand_as(pt))
            gap = quat_apply_inverse(qh, pw - face)[:, 0]*1000.0
            F = -ax*(st["f0"]/4.0*decay(gap)*on)[:, None]                          # on the tip: toward the face
            f_t += F; m_t += torch.cross(pw - ct, F, dim=-1); f_h -= F; m_h += torch.cross(pw - ch, -F, dim=-1)
        k = self._kc*st["f0"]/4.0*decay(e[:, 0]); lim = st["f0"]/4.0*decay(e[:, 0])
        fy = torch.maximum(torch.minimum(-k*e[:, 1]/1000.0, lim), -lim)*on
        fz = torch.maximum(torch.minimum(-k*e[:, 2]/1000.0, lim), -lim)*on
        Fc = quat_apply(qh, torch.stack([torch.zeros_like(fy), fy, fz], dim=-1))     # the centring
        f_t += Fc; m_t += torch.cross(tip - ct, Fc, dim=-1); f_h -= Fc; m_h += torch.cross(face - ch, -Fc, dim=-1)
        ex = ph + quat_apply(qh, g["cable_exit"].expand_as(ph))                     # the cable at its exit
        Fk = -self._ck*(ex - g["exit_rest"]) + st["cable_pre"]
        f_h += Fk; m_h += torch.cross(ex - ch, Fk, dim=-1)
        robot.write_external_wrench_to_sim(forces=f_t[:, None, :], torques=m_t[:, None, :], body_ids=[g["tb"]])
        dock.write_external_wrench_to_sim(forces=f_h[:, None, :], torques=m_h[:, None, :], body_ids=[g["hb"]])


# ── Events ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def hood_reset(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, prob: float, f0_range: tuple[float, float],
               d50_range: tuple[float, float], vx_range: tuple[float, float], free_x: tuple[float, float] = (0.35, 0.8),
               free_y: tuple[float, float] = (-0.3, 0.3), joint_noise: float = 0.02, fixed_spawn: bool = False,
               cable_pre_n: float = 0.1, seated_prob: float = 0.0) -> None:
    """Reset event (after the seated resets): docked in `prob` of the episodes, from a random docked state of the CPU
    simulation (spawns_v3.npz) with a little joint noise; elsewhere seated free_x / free_y in front of the dock (the
    seated reset's pose moved clear of it), the hood at rest. Each episode's magnet: its pull at contact f0 (N) and the
    gap at which it halves d50 (mm); its forward command vx (m/s) while docked. fixed_spawn: env i always starts from state
    i mod N (the fidelity check against the CPU simulation), without noise. The cable's pretension: cable_pre_n (N) in a
    random direction across the hood (swing_trials draws it per trial the same way). seated_prob: the share of docked
    episodes drawn from the fully seated states (_SEATED) instead of the whole library."""
    st = hood_state(env); g = _geom(env); dev = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=dev)
    n = len(env_ids)
    docked = torch.rand(n, device=dev) < prob
    st["docked"][env_ids] = docked
    st["f0"][env_ids] = torch.empty(n, device=dev).uniform_(*f0_range)
    st["d50"][env_ids] = torch.empty(n, device=dev).uniform_(*d50_range)
    st["vx"][env_ids] = torch.empty(n, device=dev).uniform_(*vx_range)
    st["free"][env_ids] = False; st["gap"][env_ids] = 0.0; st["fresh"][env_ids] = True    # hood_command measures its gap
    th = torch.rand(n, device=dev)*2.0*math.pi
    st["cable_pre"][env_ids] = torch.stack([torch.zeros_like(th), cable_pre_n*torch.cos(th), cable_pre_n*torch.sin(th)], dim=-1)
    qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
    for qa, da in g["hood_q"]:
        qpos[env_ids, qa] = 0.0; qvel[env_ids, da] = 0.0
    fr = env_ids[~docked]
    if len(fr):
        qpos[fr, 0] = torch.empty(len(fr), device=dev).uniform_(*free_x)
        qpos[fr, 1] = torch.empty(len(fr), device=dev).uniform_(*free_y)
    dk = env_ids[docked]
    if len(dk):
        k = dk % len(_SP["root"]) if fixed_spawn else torch.randint(0, len(_SP["root"]), (len(dk),), device=dev)
        if seated_prob > 0 and not fixed_spawn:
            seated = torch.as_tensor(_SEATED, device=dev)[torch.randint(0, len(_SEATED), (len(dk),), device=dev)]
            k = torch.where(torch.rand(len(dk), device=dev) < seated_prob, seated, k)
        if fixed_spawn: joint_noise = 0.0
        root = torch.tensor(_SP["root"], device=dev, dtype=qpos.dtype)[k]
        qpos[dk, 0:7] = root; qvel[dk, 0:6] = 0.0
        J = torch.tensor(_SP["joints"], device=dev, dtype=qpos.dtype)[k]
        for i, nm in enumerate(_SP["joint_names"].tolist()):
            qa, da = g["robot_q"][nm]
            qpos[dk, qa] = J[:, i] + torch.randn(len(dk), device=dev)*joint_noise; qvel[dk, da] = 0.0
        Hq = torch.tensor(_SP["hood"], device=dev, dtype=qpos.dtype)[k]
        for i, (qa, da) in enumerate(g["hood_q"]):
            qpos[dk, qa] = Hq[:, i]
        st["x0"][dk] = root[:, 0]


def hood_command(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, twist_name: str = "twist", head_name: str = "head_pose",
                 free_mm: float = 6.0) -> None:
    """Step event (after the resets and the forward pass, before the observations): docked episodes scoot forward at
    their vx with the head command zero (the runtime zeroes the head while a skill runs); their gap to the face (mm) for
    the critic and the strain, and whether they are free. An episode just reset starts hood_progress from its own gap."""
    del env_ids
    st = hood_state(env)
    e = tip_error(env)
    st["gap"] = torch.where(st["docked"], e[:, 0], torch.zeros_like(e[:, 0]))
    st["gap_rew"] = torch.where(st["fresh"], st["gap"], st["gap_rew"]); st["fresh"][:] = False
    st["free"] |= st["docked"] & (st["gap"] > free_mm)
    d = st["docked"]
    if bool(d.any()):
        cmd = env.command_manager.get_term(twist_name).vel_command_b
        cmd[d, 0] = st["vx"][d]; cmd[d, 1] = 0.0; cmd[d, 2] = 0.0
        hp = env.command_manager.get_term(head_name)
        hp.command[d] = 0.0


# ── Rewards and observations ────────────────────────────────────────────────────────────────────────────────────────
def hood_progress(env: ManagerBasedRlEnv, lo_mm: float = 0.0, hi_mm: float = 15.0) -> torch.Tensor:
    """Docked episodes: potential-based progress of the tip out of the socket and away from the face (the gap, clipped to
    [lo_mm, hi_mm], per second; POSITIVE weight), measured after this step's physics against the last step's (an episode
    starts from its spawn's gap). Rocking earns nothing net; a terminated episode pays its progress back."""
    st = getattr(env, "_hood", None)
    if st is None:
        return torch.zeros(env.num_envs, device=env.device)
    phi = lambda x: x.clamp(lo_mm, hi_mm)
    e = tip_error(env)
    gap = torch.where(st["docked"], e[:, 0], torch.zeros_like(e[:, 0]))
    dead = env.termination_manager.terminated.float()
    r = (phi(gap) - phi(st["gap_rew"]) - dead*phi(gap))/env.step_dt
    st["gap_rew"] = gap
    return torch.nan_to_num(r*st["docked"].float(), nan=0.0)


def hood_strain(env: ManagerBasedRlEnv, x_free_mm: float = 0.3, tilt_free_deg: float = 1.5, stop_margin_mm: float = 1.0) -> torch.Tensor:
    """Docked episodes, a cost (≥ 0: NEGATIVE weight): the hood pushed off its stage. Back/out and the tilts are stiff
    (soft joint equalities: their travel is force) and the slides' stops are hard: mm of back/out past x_free_mm, deg of
    tilt past tilt_free_deg, mm into the last stop_margin_mm of a slide's travel. Pulling the tip out by force (standing up
    while held, yanking) shows here."""
    st = getattr(env, "_hood", None)
    if st is None:
        return torch.zeros(env.num_envs, device=env.device)
    g = _geom(env); q = env.sim.data.qpos
    hx, hy, hz = (q[:, g["hood_q"][i][0]]*1000.0 for i in range(3))
    tilt = torch.stack([q[:, g["hood_q"][i][0]] for i in (3, 4, 5)], dim=-1).abs().amax(-1)*180.0/math.pi
    c = (hx.abs() - x_free_mm).clamp(min=0.0) + (tilt - tilt_free_deg).clamp(min=0.0)
    c = c + (hy.abs() - (16.0 - stop_margin_mm)).clamp(min=0.0) + (hz - (15.0 - stop_margin_mm)).clamp(min=0.0)
    return c*st["docked"].float()


def hood_critic_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Privileged (critic only), as the released critic's three: docked or not, the magnet's pull (N/8) and the gap
    (mm/20, clipped), so the released checkpoint's critic loads."""
    st = getattr(env, "_hood", None)
    if st is None:
        return torch.zeros(env.num_envs, 3, device=env.device)
    act = st["docked"].float()
    return torch.stack([act, st["f0"]*act/8.0, (st["gap"].clamp(-5.0, 20.0)/20.0)*act], dim=-1)


def hood_free_frac(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Docked episodes that are free (for logging as a reward at weight 0)."""
    st = getattr(env, "_hood", None)
    if st is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (st["free"] & st["docked"]).float()
