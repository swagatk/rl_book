"""
Atari environments for the DQN agent: 84x84 grey-scale images, with the
last four frames stacked along the channel axis.
"""
import ale_py
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import (AtariPreprocessing, FrameStackObservation,
                                TransformObservation)

gym.register_envs(ale_py)      # makes the ALE/... names available


class ClipReward(gym.Wrapper):
  """The agent learns from the sign of the reward: -1, 0 or +1. The
  score of the game is reported in info."""
  def step(self, action):
    state, reward, terminated, truncated, info = self.env.step(action)
    info["original_reward"] = float(reward)
    return state, float(np.sign(reward)), terminated, truncated, info


def make_atari(name="ALE/MsPacman-v5", clip_reward=True,
               render_mode=None):
  # the wrapper repeats each action for four frames, so that must not
  # happen in the emulator as well
  env = gym.make(name, frameskip=1, render_mode=render_mode)
  env = AtariPreprocessing(env, frame_skip=4, screen_size=84)
  env = FrameStackObservation(env, 4)        # shape (4, 84, 84)
  space = gym.spaces.Box(0, 255, (84, 84, 4), np.uint8)
  env = TransformObservation(
      env, lambda x: np.moveaxis(x, 0, -1), space)
  return ClipReward(env) if clip_reward else env
