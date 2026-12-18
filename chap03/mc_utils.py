"""
Helpers shared by the Chapter 3 scripts: making the Blackjack
environment, generating episodes, computing returns, and recording
provenance for result files.
"""
import platform
import subprocess
import sys

import gymnasium as gym
import numpy as np


def make_env():
  # Gymnasium registers Blackjack-v1 with sab=True, under which a
  # natural also beats a dealer's 21 of three or more cards. We use the
  # plain rules: every win pays +1, and equal sums are a draw.
  return gym.make("Blackjack-v1", natural=False, sab=False)


def generate_episode(env, policy, rng, seed=None):
  """Play one episode with policy(state, rng) -> action.
  Returns a list of (state, action, reward) tuples, where reward is
  the reward received after taking action in state."""
  episode = []
  state, _ = env.reset(seed=seed)
  while True:
    action = policy(state, rng)
    next_state, reward, terminated, truncated, _ = env.step(action)
    episode.append((state, action, reward))
    if terminated or truncated:
      return episode
    state = next_state


def compute_returns(episode, gamma=1.0):
  """G_t for every step t of the episode, computed backwards
  with G_t = r_{t+1} + gamma * G_{t+1} and G_T = 0."""
  G, returns = 0.0, []
  for state, action, reward in reversed(episode):
    G = reward + gamma * G
    returns.append(G)
  return returns[::-1]


def provenance(**extra):
  try:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                     stderr=subprocess.DEVNULL).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "."],
                                         text=True, stderr=subprocess.DEVNULL).strip())
  except Exception:
    commit, dirty = "unknown", None
  record = {"git_commit": commit, "git_dirty": dirty,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "gymnasium": gym.__version__, "numpy": np.__version__,
            "command": " ".join(sys.argv)}
  record.update(extra)
  return record
