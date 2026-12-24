"""
Helpers shared by the Chapter 8 scripts. The critic, the networks and
the replay buffer are those of Chapters 5 and 6.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "chap06"))

from pg_utils import (ReplayBuffer, dense_network, provenance,  # noqa: E402,F401
                      seed_everything, unpack)
from ddpg import Critic  # noqa: E402,F401

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from gymnasium import wrappers  # noqa: E402


def make_env(name, hide_goal=False, **kwargs):
  """An environment with vector states and actions from -1 to 1."""
  if name.startswith("Fetch"):
    import gymnasium_robotics
    gym.register_envs(gymnasium_robotics)
  env = gym.make(name, **kwargs)
  if isinstance(env.observation_space, gym.spaces.Dict):
    # put the goal and the state of the robot into one vector
    if hide_goal:               # only to show what happens without it
      env = wrappers.FilterObservation(env, ["observation"])
    env = wrappers.FlattenObservation(env)
  return wrappers.RescaleAction(env, np.float32(-1), np.float32(1))


def evaluate(env, select_action, n_episodes=100, seed=10_000):
  """Run n_episodes, each reset with its own seed (seed, seed+1, ...).
  An episode is a success if the environment says so at its last step."""
  returns, steps, successes = [], [], []
  for i in range(n_episodes):
    state, _ = env.reset(seed=seed + i)
    score, t = 0.0, 0
    while True:
      state, reward, terminated, truncated, info = \
          env.step(select_action(state))
      score += float(reward)
      t += 1
      if terminated or truncated:
        break
    returns.append(score)
    steps.append(t)
    if "is_success" in info:
      successes.append(float(info["is_success"]))
  return {"mean_return": float(np.mean(returns)),
          "mean_steps": float(np.mean(steps)),
          "success_rate": float(np.mean(successes)) if successes else None,
          "returns": returns}
