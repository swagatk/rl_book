"""
Helpers shared by the Chapter 2 scripts: making the environments, running
seeded evaluation episodes, and recording provenance for result files.
"""
import json
import platform
import subprocess
import sys

import gymnasium as gym
import numpy as np

# Gymnasium 1.3 removed Taxi-v3; with its default settings,
# Taxi-v4 is the same deterministic task.
ENVIRONMENTS = {
    "frozenlake": lambda: gym.make("FrozenLake-v1", map_name="4x4",
                                   is_slippery=True),
    "taxi": lambda: gym.make("Taxi-v4"),
}


def make_env(name):
  return ENVIRONMENTS[name]()


def run_episodes(env, select_action, n_episodes=1000, seed=0):
  """Run n_episodes, each reset with its own seed (seed, seed+1, ...).
  An episode ends when the environment terminates it (goal reached,
  or a hole in Frozen Lake) or truncates it at its time limit.
  Success means it terminated with a positive final reward."""
  returns, steps, successes, truncations = [], [], 0, 0
  for i in range(n_episodes):
    state, _ = env.reset(seed=seed + i)
    total, t = 0.0, 0
    while True:
      action = select_action(state)
      state, reward, terminated, truncated, _ = env.step(action)
      total += reward
      t += 1
      if terminated or truncated:
        break
    returns.append(total)
    steps.append(t)
    successes += int(terminated and reward > 0)
    truncations += int(truncated)
  return {"episodes": n_episodes,
          "mean_return": float(np.mean(returns)),
          "std_return": float(np.std(returns)),
          "mean_steps": float(np.mean(steps)),
          "success_rate": successes / n_episodes,
          "truncated_rate": truncations / n_episodes}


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


def save_results(path, results, **extra):
  if path:
    with open(path, "w") as f:
      json.dump({"results": results, "provenance": provenance(**extra)}, f, indent=2)
