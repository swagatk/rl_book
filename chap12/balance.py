"""
CartPole episodes that a simulated human compares in pairs. All of
them have the same length: if the pole falls, everything stops.
"""
import os
import sys

import gymnasium as gym
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "chap06"))

T, SPOT = 200, 1.0           # steps per episode; the favourite place


def rollout(act, seeds):
  """One episode for each seed, which decides the start. act(states)
  returns one action per episode. Returns the states (n, T + 1, 4),
  the actions (n, T), and 1 where the pole stood before the action."""
  envs = [gym.make("CartPole-v1").unwrapped for _ in seeds]
  s = np.array([e.reset(seed=int(i))[0] for e, i in zip(envs, seeds)])
  states, actions, alive = [s], [], []
  up = np.ones(len(envs), bool)
  for _ in range(T):
    a, before, s = act(s), up.copy(), s.copy()
    for i in np.flatnonzero(before):
      s[i], _, fallen, _, _ = envs[i].step(int(a[i]))
      up[i] = not fallen
      if fallen:
        s[i, [1, 3]] = 0.0      # cart and pole stop
    states.append(s)
    actions.append(a)
    alive.append(before)
  return (np.stack(states, 1).astype(np.float32),
          np.stack(actions, 1).astype(np.int32),
          np.stack(alive, 1).astype(np.float32))


def fallen(states):
  return (np.abs(states[..., 0]) > 2.4) | (np.abs(states[..., 2])
                                           > 12 * np.pi / 180)


def true_return(states):
  """What the human likes: a standing pole, and the cart near SPOT.
  From 0 (bad) to 1 (perfect). The algorithms never see it."""
  near = np.maximum(1 - np.abs(states[..., 0] - SPOT) / 2, 0)
  return np.where(fallen(states), 0.0, near)[:, 1:].mean(1)


class Human:
  """Compares two episodes. The larger the difference, the more
  reliable the answer (Bradley-Terry model)."""
  def __init__(self, seed=0, sharpness=20.0):
    self.rng = np.random.default_rng([1, seed])
    self.sharpness = sharpness

  def probability(self, first, second):
    d = true_return(first) - true_return(second)
    return 1 / (1 + np.exp(-self.sharpness * d))

  def prefers_first(self, first, second):
    p = self.probability(first, second)
    return self.rng.random(len(p)) < p


def ask(human, first, second):
  """Shows the human pairs of episodes from rollout, with the same
  starts. Returns the preferred episodes and the other ones."""
  yes = human.prefers_first(first[0], second[0])

  def choose(yes):
    return [np.where(yes.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)
            for x, y in zip(first, second)]
  return choose(yes), choose(~yes)


def demonstrations(n, seed=0):
  """Episodes of a controller that keeps the cart at a place which is
  different in every episode. 20% of its actions are mistakes."""
  rng = np.random.default_rng(seed)
  place = rng.uniform(-1, 1, n)

  def act(s):
    x = np.clip(s[:, 0] - place, -0.5, 0.5)
    push = 0.1 * x + 0.2 * s[:, 1] + s[:, 2] + 0.3 * s[:, 3]
    a = (push > 0).astype(np.int32)
    return np.where(rng.random(n) < 0.2, 1 - a, a)
  return rollout(act, 1000 * seed + np.arange(n))
