"""
Helpers for the Chapter 5 scripts: seeding, evaluation on seeded
episodes, and provenance.
"""
import os
import platform
import subprocess
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import gymnasium as gym
import keras
import numpy as np
import tensorflow as tf


def seed_everything(seed):
  """Seed Python, NumPy and TensorFlow, and ask TensorFlow for
  deterministic operations. Results can still differ between machines
  and library versions."""
  keras.utils.set_random_seed(seed)
  tf.config.experimental.enable_op_determinism()


def evaluate(env, select_action, n_episodes=100, seed=10_000):
  """Run n_episodes, each reset with its own seed (seed, seed+1, ...)."""
  returns, steps, terminations = [], [], 0
  for i in range(n_episodes):
    state, _ = env.reset(seed=seed + i)
    score, t = 0.0, 0
    while True:
      state, reward, terminated, truncated, _ = \
          env.step(select_action(state))
      score += reward
      t += 1
      if terminated or truncated:
        break
    returns.append(float(score))
    steps.append(t)
    terminations += int(terminated)
  return {"mean_return": float(np.mean(returns)),
          "mean_steps": float(np.mean(steps)),
          "terminated_rate": terminations / n_episodes,
          "returns": returns}


def provenance(**extra):
  def git(*args):
    return subprocess.check_output(["git", *args], text=True,
                                   stderr=subprocess.DEVNULL).strip()
  try:
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "."))
  except Exception:
    commit, dirty = "unknown", None
  record = {"git_commit": commit, "git_dirty": dirty,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "gymnasium": gym.__version__, "numpy": np.__version__,
            "tensorflow": tf.__version__, "keras": keras.__version__,
            "gpus": len(tf.config.list_physical_devices("GPU")),
            "command": " ".join(sys.argv)}
  record.update(extra)
  return record
