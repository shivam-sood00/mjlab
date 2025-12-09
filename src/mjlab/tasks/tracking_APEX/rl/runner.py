import os
import time

import torch
import wandb
from rsl_rl.env.vec_env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking_APEX.mdp.actions import JointPositionWithDecayingMotionAction
from mjlab.tasks.tracking_APEX.rl.exporter import (
  attach_onnx_metadata,
  export_motion_policy_as_onnx,
)


class MotionTrackingAPEXOnPolicyRunner(OnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
    registry_name: str | None = None,
  ):
    super().__init__(env, train_cfg, log_dir, device)
    self.registry_name = registry_name
    
    # Check if using decaying motion action
    self._has_decaying_action = False
    try:
      joint_action = self.env.unwrapped.action_manager.get_term("joint_pos")
      if isinstance(joint_action, JointPositionWithDecayingMotionAction):
        self._has_decaying_action = True
        self._decaying_action = joint_action
        print(f"[INFO] Decay factor logging enabled for {type(joint_action).__name__}")
        print(f"[INFO] Decay schedule: {joint_action._decay_iterations} iterations, "
              f"{joint_action._constant_prior_iterations} constant prior")
      else:
        print(f"[INFO] Using {type(joint_action).__name__}, decay factor logging disabled")
    except (AttributeError, KeyError):
      pass

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
    """Override learn to update decay factor each iteration."""
    if not self._has_decaying_action:
      super().learn(num_learning_iterations, init_at_random_ep_len)
      return
    
    # Wrap the environment's step to update decay factor before each rollout
    original_step = self.env.step
    
    def wrapped_step(actions):
      # Update decay factor at current iteration before stepping
      self._decaying_action.set_iteration(self.current_learning_iteration)
      return original_step(actions)
    
    # Replace env.step temporarily
    self.env.step = wrapped_step
    
    # Also add decay factor logging
    if self.logger and not self.logger.disable_logs:
      original_log = self.logger.log
      
      def wrapped_log(*args, **kwargs):
        decay_factor = self._decaying_action._decay_factor.item()
        self.logger.writer.add_scalar(
          "Train/reference_decay_factor",
          decay_factor,
          self.current_learning_iteration
        )
        return original_log(*args, **kwargs)
      
      self.logger.log = wrapped_log
      
      # Call parent learn
      super().learn(num_learning_iterations, init_at_random_ep_len)
      
      # Restore
      self.logger.log = original_log
    else:
      super().learn(num_learning_iterations, init_at_random_ep_len)
    
    # Restore env.step
    self.env.step = original_step

  def save(self, path: str, infos=None):
    """Save the model and training information."""
    super().save(path, infos)
    if self.logger.logger_type in ["wandb"]:
      policy_path = path.split("model")[0]
      filename = policy_path.split("/")[-2] + ".onnx"
      if self.alg.policy.actor_obs_normalization:
        normalizer = self.alg.policy.actor_obs_normalizer
      else:
        normalizer = None
      export_motion_policy_as_onnx(
        self.env.unwrapped,
        self.alg.policy,
        normalizer=normalizer,
        path=policy_path,
        filename=filename,
      )
      attach_onnx_metadata(
        self.env.unwrapped,
        wandb.run.name,  # type: ignore
        path=policy_path,
        filename=filename,
      )
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

      # link the artifact registry to this run
      if self.registry_name is not None:
        wandb.run.use_artifact(self.registry_name)  # type: ignore
        self.registry_name = None
