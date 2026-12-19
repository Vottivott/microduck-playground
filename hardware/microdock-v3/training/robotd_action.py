"""Joint position targets as Microduck's runtime makes them (pollen-robotics/microduck robotd, 0a42f5e: control.rs
Controller::tick, seed_from_pose; main.rs voltage_adapt), for a policy that will run under it:

- target = default + scale * (nominal_v / V) * action: robotd's voltage_adapt (on by default) scales every action by the
  nominal 7.4 V over the measured battery voltage (clamped 6..9.5 V); V here is the BAM actuator's per-env vin;
- then a first-order low-pass on the targets against the previous tick's (filtered) targets: head 0.5, legs 0.7
  (robotd.toml head_lowpass / legs_lowpass, global for every network, skills included);
- at a reset, the filter is anchored at the pose the robot holds and the observed previous action is the offset that
  would have produced it (seed_from_pose: a skill starts from a held seat, not from "I just commanded home").

The observation's previous action stays the raw policy output, as robotd feeds it back.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg

HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


@dataclass(kw_only=True)
class RobotdJointPositionActionCfg(JointPositionActionCfg):
    head_alpha: float = 0.5
    legs_alpha: float = 0.7
    nominal_v: float = 7.4
    voltage_adapt: bool = True
    seed_from_pose: bool = True

    def build(self, env: ManagerBasedRlEnv) -> "RobotdJointPositionAction":
        return RobotdJointPositionAction(self, env)


class RobotdJointPositionAction(JointPositionAction):
    def __init__(self, cfg: RobotdJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        n, j, dev = env.num_envs, self.action_dim, env.device
        head = torch.tensor([any(h in nm for h in HEAD_JOINTS) for nm in self.target_names], device=dev)
        assert int(head.sum()) == 4, self.target_names
        self._alpha = torch.where(head, cfg.head_alpha, cfg.legs_alpha).float()[None, :]
        self._prev = torch.zeros(n, j, device=dev)
        self._anchored = torch.zeros(n, dtype=torch.bool, device=dev)
        self._vin = None

    def _volts(self) -> torch.Tensor:
        if self._vin is None:
            vin = [a.vin_tensor for a in self._entity.actuators if hasattr(a, "vin_tensor")]
            self._vin = vin[0] if vin else torch.full((self._env.num_envs, 1), self.cfg.nominal_v, device=self._env.device)
        return self._vin

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        scale = self._scale
        if self.cfg.voltage_adapt:
            scale = scale*(self.cfg.nominal_v/self._volts().clamp(6.0, 9.5))
        tgt = self._raw_actions*scale + self._offset
        a = self._alpha
        tgt = torch.where(self._anchored[:, None], a*tgt + (1.0 - a)*self._prev, tgt)
        self._prev = tgt.clone(); self._anchored[:] = True
        if self.cfg.clip is not None:
            tgt = torch.clamp(tgt, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        self._processed_actions = tgt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self._env.num_envs, device=self._env.device)
        if not self.cfg.seed_from_pose:
            self._anchored[env_ids] = False
            return
        q = self._entity.data.joint_pos[env_ids][:, self._target_ids]
        self._prev[env_ids] = q; self._anchored[env_ids] = True
        seed = q - self._offset[env_ids]                       # robotd: pose - default (the sitstand's scale 1)
        self._raw_actions[env_ids] = seed
        am = self._env.action_manager                          # the observed previous action (the manager zeroed it)
        i0 = 0
        for term in am._terms.values():
            if term is self: break
            i0 += term.action_dim
        am._action[env_ids, i0:i0 + self.action_dim] = seed
