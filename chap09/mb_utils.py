"""
Helpers shared by the Chapter 9 scripts. Networks, evaluation and
provenance are those of Chapters 5, 6 and 8.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "chap08"))

import sac_utils  # noqa: E402
from sac_utils import (dense_network, evaluate, provenance,  # noqa: E402,F401
                       seed_everything)

import numpy as np  # noqa: E402
from gymnasium import wrappers  # noqa: E402


def make_env(name, hide_velocity=False, n_stack=1):
  """An environment with actions from -1 to 1. Without the velocity,
  one observation of Pendulum does not show how it moves. With
  n_stack=2, the state consists of the last two observations."""
  env = sac_utils.make_env(name)
  if hide_velocity:
    space = env.observation_space
    env = wrappers.TransformObservation(
        env, lambda s: s[:2],
        type(space)(space.low[:2], space.high[:2], dtype=space.dtype))
  if n_stack > 1:
    env = wrappers.FlattenObservation(
        wrappers.FrameStackObservation(env, n_stack))
  return env


def evaluate_agent(env, agent, n_episodes=100, seed=10_000):
  """evaluate() for agents that keep something in memory during an
  episode: agent.reset() clears it at the start of each episode."""
  returns = []
  for i in range(n_episodes):
    agent.reset()
    returns += evaluate(env, agent.act, 1, seed + i)["returns"]
  return {"mean_return": float(np.mean(returns)), "returns": returns}
