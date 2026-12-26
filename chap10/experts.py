"""
The experts that give the demonstrations, and helpers to record them.
"""
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "chap08"))


def lander_expert(s):
  """The heuristic controller of Gymnasium for Lunar Lander: tilt towards
  the landing pad, and slow the fall."""
  x, y, vx, vy, angle, spin, left, right = s
  angle_todo = 0.5 * (np.clip(0.5 * x + vx, -0.4, 0.4) - angle) - spin
  hover_todo = 0.5 * (0.55 * abs(x) - y) - 0.5 * vy
  if left or right:             # a leg touches the ground
    angle_todo, hover_todo = 0.0, -0.5 * vy
  return np.clip([20 * hover_todo - 1, -20 * angle_todo], -1, 1)


class LanderExpert:
  def reset(self, rng):         # its actions depend only on the state
    pass

  def act(self, s):
    return lander_expert(s)


class PickExpert:
  """Picks up the cube and moves it to the goal, in four phases: move
  above the cube, move down, close the gripper, move to the goal. With
  pauses=True, it hesitates like a person before it moves down, and
  the lengths of the pause and the grasp differ between episodes."""
  def __init__(self, pauses=False):
    self.pauses = pauses

  def reset(self, rng):
    self.phase, self.wait, self.pause, self.close = 0, 0, 0, 8
    if self.pauses:
      self.pause = rng.integers(3, 13)
      self.close = rng.integers(6, 13)

  def act(self, s):
    hand, cube, goal = s[:3], s[3:6], s[-3:]
    above = cube + [0, 0, 0.08]
    move, grip = np.zeros(3), 1.0              # 1.0 opens the gripper
    if self.phase == 0:
      move = above - hand
      if np.linalg.norm(move) < 0.015:
        self.phase = 1
    if self.phase == 1:         # hesitate, then move down
      self.wait += 1
      move = np.zeros(3) if self.wait <= self.pause else cube - hand
      if np.linalg.norm(cube - hand) < 0.01:
        self.phase, self.wait = 2, 0
    if self.phase == 2:
      move, grip = np.zeros(3), -1.0
      self.wait += 1
      if self.wait > self.close:
        self.phase = 3
    if self.phase == 3:
      move, grip = goal - cube, -1.0
    return np.append(np.clip(12 * move, -1, 1), grip)


class MemorylessExpert:
  """Also picks up the cube, but never waits: it lifts the cube as soon as
  its state shows that the gripper has closed. So its action depends only
  on the present state."""
  def reset(self, rng):
    pass

  def act(self, s):
    hand, cube, goal, width = s[:3], s[3:6], s[-3:], s[9:11].sum()
    distance = np.linalg.norm(cube - hand)
    if distance < 0.035 and width < 0.052:     # it holds the cube
      return np.append(np.clip(12 * (goal - cube), -1, 1), -1.0)
    if distance < 0.015:                       # close the gripper
      return np.array([0.0, 0.0, 0.0, -1.0])
    over_cube = np.linalg.norm((cube - hand)[:2]) < 0.015
    move = cube - hand if over_cube else cube + [0, 0, 0.08] - hand
    return np.append(np.clip(12 * move, -1, 1), 1.0)


def make_env(name):
  if "Fetch" not in name:
    return gym.make(name, continuous=True)
  import gymnasium_robotics
  gym.register_envs(gymnasium_robotics)
  # one vector: observation, then the goal
  env = gym.make(name, max_episode_steps=100)
  env = gym.wrappers.FilterObservation(env, ["observation", "desired_goal"])
  return gym.wrappers.TransformObservation(
      env, lambda o: np.append(o["observation"], o["desired_goal"]),
      gym.spaces.Box(-np.inf, np.inf, (28,), np.float64))


def run_episode(env, act, seed, hold=None):
  """Returns the states, the actions, the return, and whether the task was
  solved at the end (Fetch: cube at the goal; lander: return of 200 or
  more). With hold=n, a Fetch episode ends n steps after it is solved."""
  s, _ = env.reset(seed=seed)
  states, actions, total, done, n_solved = [], [], 0.0, False, 0
  while not done:
    a = np.float32(act(s))
    states.append(s)
    actions.append(a)
    s, r, terminated, truncated, info = env.step(a)
    total += float(r)
    n_solved += info.get("is_success", 0)
    done = terminated or truncated or (hold and n_solved > hold)
  solved = info["is_success"] if "is_success" in info else total >= 200
  return np.float32(states), np.array(actions), total, float(solved)


def collect(env, expert, n_demos, seed=0, hold=10):
  """Records n_demos solved episodes as pairs (states, actions). They
  end soon after the task is solved: many steps in which the expert
  only waits would teach the policy to wait."""
  demos, rng, i = [], np.random.default_rng(seed), 0
  while len(demos) < n_demos:
    expert.reset(rng)
    states, actions, _, solved = run_episode(env, expert.act,
                                             1000 * seed + i, hold)
    if solved:
      demos.append((states, actions))
    i += 1
  return demos


def evaluate(env, runner, n_episodes=100, seed=100_000):
  """Mean return, success rate, and mean change of the action from one
  step to the next (small values: smooth movements)."""
  results = []
  for i in range(n_episodes):
    runner.reset()
    _, a, total, solved = run_episode(env, runner.act, seed + i)
    results.append((total, solved, np.abs(np.diff(a, axis=0)).mean()))
  total, solved, change = np.mean(results, axis=0)
  return dict(mean_return=float(total), success_rate=float(solved),
              change=float(change))
