"""
Reward shaping for MountainCar-v0 with a potential function based on
the mechanical energy of the car.
"""
import gymnasium as gym
import numpy as np


def energy(state):
  """Energy of the car, scaled so that it is 0 at rest at the bottom of
  the valley and 1 at rest at the flag (x = 0.5)."""
  x, v = state
  def raw(x, v):          # kinetic plus potential energy per unit mass
    return 0.5 * v**2 + 0.0025 / 3 * np.sin(3 * x)
  bottom, flag = raw(-np.pi / 6, 0.0), raw(0.5, 0.0)
  return (raw(x, v) - bottom) / (flag - bottom)


class EnergyShaping(gym.Wrapper):
  """Adds gamma * phi(s') - phi(s) to the reward, with the potential
  phi(s) = scale * (energy(s) - 1) and phi = 0 in terminal states."""
  def __init__(self, env, gamma=0.99, scale=10.0):
    super().__init__(env)
    self.gamma, self.scale = gamma, scale

  def potential(self, state):
    return self.scale * (energy(state) - 1.0)

  def reset(self, **kwargs):
    state, info = self.env.reset(**kwargs)
    self.phi = self.potential(state)
    return state, info

  def step(self, action):
    state, reward, terminated, truncated, info = self.env.step(action)
    phi = 0.0 if terminated else self.potential(state)
    info["original_reward"] = reward
    reward += self.gamma * phi - self.phi
    self.phi = phi
    return state, float(reward), terminated, truncated, info
