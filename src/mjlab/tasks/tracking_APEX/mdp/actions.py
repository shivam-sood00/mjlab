"""Custom actions for tracking_APEX task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions_config import JointActionCfg
from mjlab.envs.mdp.actions.joint_actions import JointAction
from mjlab.managers.action_manager import ActionTerm

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking_APEX.mdp.commands import MotionCommand

__all__ = [
  "JointPositionWithMotionAction",
  "JointPositionWithMotionActionCfg",
  "JointPositionWithDecayingMotionAction",
  "JointPositionWithDecayingMotionActionCfg",
]


class JointPositionWithMotionAction(JointAction):
  """Joint position action that adds RL action as residual on top of reference motion."""

  _motion_command: MotionCommand

  def __init__(
    self, cfg: JointPositionWithMotionActionCfg, env: ManagerBasedRlEnv
  ):
    super().__init__(cfg=cfg, env=env)

    from mjlab.tasks.tracking_APEX.mdp.commands import MotionCommand

    self._motion_command = env.command_manager.get_term(cfg.motion_command_name)  # type: ignore

  def apply_actions(self) -> None:
    reference_joint_pos = self._motion_command.motion.joint_pos[
      self._motion_command.time_steps
    ]
    target_joint_pos = reference_joint_pos + self._processed_actions

    self._asset.set_joint_position_target(
      target_joint_pos, joint_ids=self._joint_ids
    )


@dataclass(kw_only=True)
class JointPositionWithMotionActionCfg(JointActionCfg):
  """Configuration for joint position action with motion reference."""

  class_type: type[ActionTerm] = JointPositionWithMotionAction

  motion_command_name: str = "motion"
  """Name of the motion command term to get reference from. Defaults to 'motion'."""


class JointPositionWithDecayingMotionAction(JointAction):
  """Joint position action with reference motion that decays over training iterations.

  The reference motion influence uses a cosine decay schedule, transitioning smoothly
  from full imitation to independent learning.

  Formula: target = reference × decay_factor + rl_action × scale

  Decay schedule:
  - Phase 1 (0 to constant_prior_iterations): decay_factor = 1.0
  - Phase 2 (cosine decay): decay_factor = 0.5 × (1 + cos(π × progress))
  - Phase 3 (after decay completes): decay_factor = 0.0
  """

  cfg: JointPositionWithDecayingMotionActionCfg
  _motion_command: MotionCommand
  _current_iteration: torch.Tensor
  _decay_factor: torch.Tensor

  def __init__(
    self, cfg: JointPositionWithDecayingMotionActionCfg, env: ManagerBasedRlEnv
  ):
    super().__init__(cfg=cfg, env=env)

    from mjlab.tasks.tracking_APEX.mdp.commands import MotionCommand

    self._motion_command = env.command_manager.get_term(cfg.motion_command_name)  # type: ignore

    self._current_iteration = torch.tensor(0, dtype=torch.long, device=self.device)
    self._decay_factor = torch.ones(1, device=self.device)

  def set_iteration(self, iteration: int) -> None:
    """Update the current training iteration for decay calculation."""
    self._current_iteration = torch.tensor(iteration, dtype=torch.long, device=self.device)

    if iteration < self.cfg.constant_prior_iterations:
      self._decay_factor = torch.ones(1, device=self.device)
    elif iteration < self.cfg.constant_prior_iterations + self.cfg.decay_iterations:
      progress = (iteration - self.cfg.constant_prior_iterations) / self.cfg.decay_iterations
      decay_value = 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress)))
      self._decay_factor = torch.tensor(decay_value, device=self.device)
    else:
      self._decay_factor = torch.zeros(1, device=self.device)

  def apply_actions(self) -> None:
    reference_joint_pos = self._motion_command.motion.joint_pos[
      self._motion_command.time_steps
    ]
    decayed_reference = reference_joint_pos * self._decay_factor
    target_joint_pos = decayed_reference + self._processed_actions

    self._asset.set_joint_position_target(
      target_joint_pos, joint_ids=self._joint_ids
    )


@dataclass(kw_only=True)
class JointPositionWithDecayingMotionActionCfg(JointActionCfg):
  """Configuration for joint position action with decaying motion reference.

  Uses cosine decay schedule:
  - Iterations 0 to constant_prior_iterations: Full reference (decay_factor = 1.0)
  - Iterations constant_prior_iterations to (constant_prior_iterations + decay_iterations):
    Cosine decay from 1.0 to 0.0
  - After (constant_prior_iterations + decay_iterations): No reference (decay_factor = 0.0)
  """

  class_type: type[ActionTerm] = JointPositionWithDecayingMotionAction

  motion_command_name: str = "motion"
  """Name of the motion command term to get reference from. Defaults to 'motion'."""
  constant_prior_iterations: int = 0
  """Number of iterations with constant full reference before decay starts. Defaults to 0."""
  decay_iterations: int = 10000
  """Number of training iterations over which to apply cosine decay to the reference motion.
  After constant_prior_iterations + decay_iterations, the policy learns without reference (pure RL)."""

