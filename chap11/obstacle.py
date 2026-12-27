"""
A small task with two good solutions: a point moves to a goal behind a
round obstacle and may pass it on the left or on the right.
"""
import gymnasium as gym
import numpy as np

RADIUS, STEP = 0.35, 0.1


class Obstacle(gym.Env):
  """State: position (x, y) and the x position of the goal, which is at
  y = 1. Action: the movement in x and y, each from -1 to 1."""
  observation_space = gym.spaces.Box(-2, 2, (3,), np.float64)
  action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    start, self.goal = self.np_random.uniform(-0.2, 0.2, 2)
    self.position, self.t = np.array([start, -1.0]), 0
    return np.append(self.position, self.goal), {}

  def step(self, action):
    self.position = self.position + STEP * np.clip(action, -1, 1)
    self.t += 1
    crash = np.linalg.norm(self.position) < RADIUS
    there = np.linalg.norm(self.position - [self.goal, 1.0]) < 0.1
    return (np.append(self.position, self.goal), float(there),
            bool(crash or there), self.t == 60,
            {"is_success": float(there)})


class ObstacleExpert:
  """Chooses a side at random and passes the obstacle there."""
  def reset(self, rng):
    side = rng.choice([-1, 1])
    self.corner = np.array([side * rng.uniform(0.5, 0.7),
                            rng.uniform(-0.1, 0.1)])
    self.passed = False

  def act(self, s):
    self.passed |= np.linalg.norm(self.corner - s[:2]) < 0.1
    target = np.array([s[2], 1.0]) if self.passed else self.corner
    move = target - s[:2]
    return move / max(np.linalg.norm(move), STEP)
