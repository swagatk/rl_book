"""Tests for the Chapter 7 code: python -m pytest chap07"""
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym
import keras
import numpy as np
import pytest
import tensorflow as tf

from ac_utils import seed_everything
from a2c import A2CAgent, Runner, n_step_returns, train_a2c
from a3c import SharedWeights, train_a3c
from actor_critic import ACAgent, train_actor_critic


class Counter(gym.Env):
  """The state counts the steps of the episode; reward = step number.
  Episodes end after `length` steps, by termination or truncation."""
  observation_space = gym.spaces.Box(0, 99, (1,), np.float32)
  action_space = gym.spaces.Discrete(2)

  def __init__(self, length, terminate):
    self.length, self.terminate = length, terminate

  def reset(self, seed=None, options=None):
    self.t = 0
    return np.zeros(1, np.float32), {}

  def step(self, action):
    self.t += 1
    end = self.t == self.length
    return (np.full(1, self.t, np.float32), float(self.t),
            end and self.terminate, end and not self.terminate, {})


class Bandit(gym.Env):         # one step; action 2 pays 1, others 0
  observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
  action_space = gym.spaces.Discrete(3)

  def reset(self, seed=None, options=None):
    return np.ones(1, np.float32), {}

  def step(self, action):
    return np.ones(1, np.float32), float(action == 2), True, False, {}


def arrays(agent_weights):
  return [np.array(w) for w in agent_weights]


# ---- one-step actor-critic
@pytest.mark.parametrize("terminated", [0.0, 1.0])
def test_actor_critic_update_known_answer(terminated):
  """Linear networks and SGD: compare with the update rules by hand."""
  seed_everything(0)
  agent = ACAgent(3, 4, hidden=(), gamma=0.9)
  agent.actor_optimizer = keras.optimizers.SGD(0.1)
  agent.critic_optimizer = keras.optimizers.SGD(0.2)
  s, s2 = np.random.default_rng(0).normal(size=(2, 3)).astype(np.float32)
  w, b = agent.critic.get_weights()
  theta, c = agent.actor.get_weights()
  v, v2 = (s @ w + b)[0], (s2 @ w + b)[0]
  delta = 2.0 + 0.9 * (1 - terminated) * v2 - v
  pi = np.array(tf.nn.softmax(s @ theta + c))
  dlogits = np.eye(4)[1] - pi
  agent.update(s, 1, np.float32(2.0), s2, np.float32(terminated))
  w2, b2 = agent.critic.get_weights()
  theta2, c2 = agent.actor.get_weights()
  # semi-gradient: no gradient flows through V(s') (factor 2: square)
  assert np.allclose(w2 - w, 0.2 * 2 * delta * s[:, None], atol=1e-5)
  assert np.allclose(b2 - b, 0.2 * 2 * delta, atol=1e-5)
  assert np.allclose(theta2 - theta, 0.1 * delta * np.outer(s, dlogits),
                     atol=1e-5)
  assert np.allclose(c2 - c, 0.1 * delta * dlogits, atol=1e-5)


@pytest.mark.parametrize("cls", [ACAgent, A2CAgent])
def test_critic_can_give_negative_values(cls):
  """Regression: the first edition had a ReLU on the critic's output."""
  assert cls(3, 2).critic.layers[-1].activation is keras.activations.linear


def test_actor_critic_learns_a_bandit():
  seed_everything(0)
  agent = ACAgent(1, 3, hidden=(16,), lr=1e-2, lr_critic=1e-2)
  train_actor_critic(Bandit(), agent, 500)
  assert agent.greedy(np.ones(1, np.float32)) == 2
  # one-step episodes: V must approach the mean reward, near 1
  assert float(agent.critic(np.ones((1, 1)))[0, 0]) > 0.7


@pytest.mark.parametrize("terminate", [True, False])
def test_truncation_is_not_treated_as_termination(terminate):
  """Regression: the time limit must not be used as a terminal state."""
  seen = []
  class Recorder:
    choose_action = staticmethod(lambda state: 0)
    def update(self, s, a, r, s_next, terminated):
      seen.append((float(s[0]), float(s_next[0]), float(terminated)))
  train_actor_critic(Counter(3, terminate), Recorder(), 4)
  assert seen == [(0, 1, 0), (1, 2, 0), (2, 3, float(terminate)), (0, 1, 0)]


# ---- A2C
def test_n_step_returns_match_the_definition():
  rng, n, m, g = np.random.default_rng(0), 7, 3, 0.9
  r, v2 = rng.normal(size=(2, n, m)).astype(np.float32)
  term, ended = np.zeros((2, n, m), np.float32)
  term[2, 0] = ended[2, 0] = 1        # environment 0 terminates at t = 2
  ended[4, 1] = 1                     # environment 1 is truncated at t = 4
  term[6, 2] = ended[6, 2] = 1        # environment 2 terminates at the end
  R = n_step_returns(r, v2, term, ended, g)
  for i in range(m):
    for t in range(n):
      k = t
      total = r[k, i]
      while not ended[k, i] and k < n - 1:
        k += 1
        total += g**(k - t) * r[k, i]
      total += g**(k - t + 1) * (1 - term[k, i]) * v2[k, i]
      assert R[t, i] == pytest.approx(total, abs=1e-5)


def test_n_step_returns_equal_gae_with_lambda_one():
  from ppo import gae
  rng = np.random.default_rng(1)
  r, v = rng.normal(size=(2, 8, 2)).astype(np.float32)
  v2 = np.vstack([v[1:], rng.normal(size=(1, 2)).astype(np.float32)])
  zero = np.zeros_like(r)
  assert np.allclose(n_step_returns(r, v2, zero, zero, 0.95),
                     gae(r, v, v2, zero, zero, 0.95, 1.0) + v, atol=1e-5)


def test_a2c_gradient_known_answer():
  seed_everything(0)
  agent = A2CAgent(3, 4, hidden=(), entropy_coeff=0.3,
                   max_grad_norm=1e9)
  rng = np.random.default_rng(0)
  s = rng.normal(size=(6, 3)).astype(np.float32)
  a, R = rng.integers(4, size=6), rng.normal(size=6).astype(np.float32)
  theta, c = agent.actor.get_weights()
  w, b = agent.critic.get_weights()
  adv = R - (s @ w + b)[:, 0]
  pi = np.array(tf.nn.softmax(s @ theta + c))
  H = -(pi * np.log(pi)).sum(1, keepdims=True)
  # dH/dlogits = -pi (log pi + H);  d log pi(a|s)/dlogits = onehot - pi
  dlogits = -((np.eye(4)[a] - pi) * adv[:, None]
              - 0.3 * pi * (np.log(pi) + H)) / 6
  grads = arrays(agent.compute_gradients(s, a, R))
  assert np.allclose(grads[0], s.T @ dlogits, atol=1e-5)
  assert np.allclose(grads[1], dlogits.sum(0), atol=1e-5)
  # critic: mean of adv^2, not of normalised advantages
  assert np.allclose(grads[2], -2 * (s.T @ adv)[:, None] / 6, atol=1e-5)
  assert np.allclose(grads[3], -2 * adv.mean(), atol=1e-5)


def test_gradients_from_a_batch_of_two_environments():
  """The batch is put together correctly: V(s') and not V(s) in the
  target, the discount, and each action with its own state."""
  seed_everything(0)
  agent = A2CAgent(3, 4, hidden=(), gamma=0.9, max_grad_norm=1e9)
  rng = np.random.default_rng(0)
  s, s2 = rng.normal(size=(2, 3, 2, 3)).astype(np.float32)
  a = np.array([[0, 1], [2, 3], [1, 0]])
  r = rng.normal(size=(3, 2)).astype(np.float32)
  term, ended = np.zeros((2, 3, 2), np.float32)
  ended[1, 0] = 1                      # environment 0 is truncated
  term[0, 1] = ended[0, 1] = 1         # environment 1 terminates
  w, b = agent.critic.get_weights()
  v2 = lambda t, i: (s2[t, i] @ w + b)[0]
  R = np.zeros((3, 2), np.float32)
  R[1, 0] = r[1, 0] + 0.9 * v2(1, 0)
  R[0, 0] = r[0, 0] + 0.9 * R[1, 0]
  R[0, 1] = r[0, 1]
  R[2] = [r[2, i] + 0.9 * v2(2, i) for i in range(2)]
  R[1, 1] = r[1, 1] + 0.9 * R[2, 1]
  order = [(t, i) for t in range(3) for i in range(2)]
  expected = agent.compute_gradients(np.array([s[k] for k in order]),
                                     np.array([a[k] for k in order]),
                                     np.array([R[k] for k in order]))
  grads = agent.gradients_from([s, a, r, s2, term, ended])
  for x, y in zip(arrays(grads), arrays(expected)):
    assert np.allclose(x, y, atol=1e-5)


def test_gradient_norm_is_limited():
  agent = A2CAgent(3, 4, max_grad_norm=0.5)
  grads = agent.compute_gradients(np.ones((6, 3), np.float32),
                                  np.zeros(6, np.int64),
                                  np.full(6, 100.0, np.float32))
  assert float(tf.linalg.global_norm(grads)) == pytest.approx(0.5, rel=1e-4)


def test_learning_rates_fall_to_zero():
  agent = A2CAgent(4, 2, lr=1e-3, lr_critic=5e-3)
  train_a2c([gym.make("CartPole-v1")], agent, 64, horizon=32)
  assert float(agent.actor_optimizer.learning_rate) == pytest.approx(5e-4)
  assert float(agent.critic_optimizer.learning_rate) == pytest.approx(2.5e-3)


def test_runner_keeps_the_last_state_and_continues():
  agent = A2CAgent(1, 2)
  runner = Runner([Counter(3, True), Counter(4, False)])
  (s, a, r, s2, term, ended), finished = runner.collect(agent, 5)
  assert s[:, 0, 0].tolist() == [0, 1, 2, 0, 1]
  assert s2[:, 0, 0].tolist() == [1, 2, 3, 1, 2]     # 3, not the reset 0
  assert s2[:, 1, 0].tolist() == [1, 2, 3, 4, 1]
  assert term.T.tolist() == [[0, 0, 1, 0, 0], [0] * 5]
  assert ended.T.tolist() == [[0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]
  assert finished == [(3, 6.0), (4, 10.0)]
  (s, *_), finished = runner.collect(agent, 1)
  assert s[0, :, 0].tolist() == [2, 1] and finished == [(1, 6.0)]


def test_a2c_learns_a_bandit():
  seed_everything(0)
  agent = A2CAgent(1, 3, hidden=(16,), lr=1e-2)
  train_a2c([Bandit() for _ in range(4)], agent, 2000, horizon=4)
  assert agent.greedy(np.ones(1, np.float32)) == 2


def test_training_is_reproducible():
  def run(kind):
    seed_everything(1)
    if kind == "ac":
      return train_actor_critic(gym.make("CartPole-v1"),
                                ACAgent(4, 2, seed=1), 300, 1)
    return train_a2c([gym.make("CartPole-v1") for _ in range(2)],
                     A2CAgent(4, 2, seed=1), 600, seed=1)
  for kind in ("ac", "a2c"):
    first = run(kind)
    assert first == run(kind) and len(first[0]) > 3, kind


# ---- A3C
def test_shared_adam_equals_keras_adam():
  rng = np.random.default_rng(0)
  weights = [rng.normal(size=shape).astype(np.float32)
             for shape in [(3, 4), (4,)]]
  rates = [0.01, 0.05]
  shared = SharedWeights(mp.get_context("spawn"), weights, rates, 400)
  variables = [keras.Variable(w) for w in weights]
  adams = [keras.optimizers.Adam(rate) for rate in rates]
  for k in range(20):
    grads = [rng.normal(size=w.shape).astype(np.float32) for w in weights]
    assert shared.apply(grads, 16) == (16 * k, k)
    for g, v, adam, rate in zip(grads, variables, adams, rates):
      adam.learning_rate = rate * (1 - 16 * k / 400)
      adam.apply_gradients([(tf.constant(g), v)])
  new, updates = shared.read()
  assert updates == 20
  for x, y in zip(new, variables):
    assert np.allclose(x, np.array(y), atol=1e-5)


@pytest.mark.slow
def test_a3c_with_two_workers():
  """The workers change the global weights and count every step."""
  seed_everything(0)
  args = dict(n_inputs=4, n_actions=2)
  before = arrays(A2CAgent(**args).weights)
  seed_everything(0)
  agent, end_steps, scores, info = train_a3c(
      "CartPole-v1", dict(args, lr=3e-3), 8000, n_workers=2, horizon=16)
  assert 8000 <= info["steps"] <= 8000 + 2 * 16
  assert info["steps"] == 16 * info["updates"]
  # each worker reads the weights right after its own update, so the
  # delays add up to the updates of the others: 1 on average
  assert info["mean_delay"] == pytest.approx(1.0, abs=0.05)
  assert end_steps == sorted(end_steps) and len(scores) == len(end_steps)
  assert sum(scores) <= info["steps"]            # reward 1 per step
  assert sum(scores) > info["steps"] - 2 * 500
  assert all(not np.allclose(x, y)
             for x, y in zip(before, arrays(agent.weights)))
  assert np.mean(scores[-20:]) > 1.5 * np.mean(scores[:20])


@pytest.mark.slow
def test_a_crash_at_the_start_is_reported():
  with pytest.raises(RuntimeError, match="crashed"):   # wrong state size
    train_a3c("CartPole-v1", dict(n_inputs=5, n_actions=2), 1000,
              n_workers=1)


def test_a_crash_during_training_is_reported(monkeypatch):
  """The workers are replaced by a process that starts and then dies."""
  import a3c
  monkeypatch.setattr(a3c, "worker", crash_after_the_start)
  with pytest.raises(RuntimeError, match="crashed"):
    train_a3c("CartPole-v1", dict(n_inputs=4, n_actions=2), 1000,
              n_workers=1)


def crash_after_the_start(index, shared, results, start, *args):
  start.wait()
  sys.exit(1)


def test_runs_with_other_steps_or_settings_are_refused(tmp_path):
  import run_experiments
  path = tmp_path / "run.json"
  settings = run_experiments.all_settings("lunarlander", "A2C")
  assert settings == dict(hidden=[128, 128], lr=1e-3, lr_critic=5e-3,
                          gamma=0.995, entropy_coeff=0.01,
                          max_grad_norm=10.0, horizon=32, n_envs=4)
  assert not run_experiments.is_done(path, 100, settings)
  path.write_text(json.dumps(dict(steps=100, settings=settings)))
  assert run_experiments.is_done(path, 100, settings)
  with pytest.raises(SystemExit):
    run_experiments.is_done(path, 200, settings)
  with pytest.raises(SystemExit):
    run_experiments.is_done(path, 100, dict(settings, lr=1.0))
