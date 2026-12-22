"""Tests for the Chapter 6 code: python -m pytest chap06"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym
import numpy as np
import pytest
import tensorflow as tf

from pg_utils import seed_everything
from ddpg import DDPGAgent, OUActionNoise, train_ddpg
from ppo import (GaussianPolicy, PPOAgent, gae, kl_divergence, log_prob,
                 train_ppo)
from reinforce import REINFORCEAgent, discounted_returns, train_reinforce


# ---- REINFORCE
def test_discounted_returns_known_answer():
  g = 0.9
  assert np.allclose(discounted_returns([1.0, 2.0, 3.0], g),
                     [1 + 2 * g + 3 * g**2, 2 + 3 * g, 3])


@pytest.mark.parametrize("baseline", [False, True])
def test_reinforce_gradient_known_answer(baseline):
  """The SGD step equals the gradient computed from pi by hand."""
  seed_everything(0)
  agent = REINFORCEAgent(3, 4, hidden=(), baseline=baseline)
  import keras
  agent.optimizer = keras.optimizers.SGD(1.0)
  rng = np.random.default_rng(0)
  s = rng.normal(size=(6, 3)).astype(np.float32)
  a, G = rng.integers(4, size=6), rng.normal(size=6).astype(np.float32)
  adv = G - (np.array(agent.value(s))[:, 0] if baseline else 0.0)
  pi = np.array(tf.nn.softmax(agent.policy(s)))
  # d log pi(a|s) / d logits = onehot(a) - pi
  dlogits = (np.eye(4)[a] - pi) * adv[:, None] / 6
  w, b = agent.policy.get_weights()
  agent.update(tf.constant(s), tf.constant(a), tf.constant(G))
  w2, b2 = agent.policy.get_weights()
  assert np.allclose(w2 - w, s.T @ dlogits, atol=1e-5)
  assert np.allclose(b2 - b, dlogits.sum(axis=0), atol=1e-5)


def test_actions_are_sampled_from_the_policy():
  agent = REINFORCEAgent(3, 4, seed=0)
  agent.policy.layers[-1].bias.assign([1.0, 0.0, -1.0, 2.0])
  s = np.ones(3, np.float32)
  p = np.array(tf.nn.softmax(agent.policy(s[None])))[0]
  n = np.bincount([agent.choose_action(s) for _ in range(8000)], minlength=4)
  assert np.allclose(n / 8000, p, atol=0.02)


def test_reinforce_learns_a_bandit():
  class Bandit(gym.Env):         # one step; action 2 pays 1, others 0
    observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(3)
    def reset(self, seed=None, options=None):
      return np.ones(1, np.float32), {}
    def step(self, action):
      return np.ones(1, np.float32), float(action == 2), True, False, {}
  seed_everything(0)
  agent = REINFORCEAgent(1, 3, hidden=(16,), lr=1e-2, seed=0)
  train_reinforce(Bandit(), agent, 400)
  assert agent.greedy(np.ones(1, np.float32)) == 2


# ---- DDPG
def make_ddpg(**kw):
  seed_everything(0)
  return DDPGAgent(3, [2.0, 1.0], seed=0, **kw)


def test_ddpg_critic_target_uses_the_next_state():
  """Regression: the first edition used mu(s) in the target."""
  agent = make_ddpg(tau=0.0)
  for net in (agent.actor_target, agent.critic_target):
    net.set_weights([w + 0.1 for w in net.get_weights()])
  rng = np.random.default_rng(0)
  s, s2 = rng.normal(size=(2, 32, 3)).astype(np.float32)
  a = rng.normal(size=(32, 2)).astype(np.float32)
  r, d = rng.random(32).astype(np.float32), np.float32(rng.random(32) < 0.3)
  y = r + 0.99 * (1 - d) * np.array(
      agent.critic_target(s2, agent.actor_target(s2)))
  with tf.GradientTape() as tape:
    loss = tf.reduce_mean((y - agent.critic(s, a))**2)
  import keras
  grads = tape.gradient(loss, agent.critic.trainable_variables)
  expected = [np.array(w) - 0.01 * np.array(g) for w, g in
              zip(agent.critic.trainable_variables, grads)]
  agent.critic_optimizer = keras.optimizers.SGD(0.01)
  agent.update(s, a, r, s2, d)
  for w, e in zip(agent.critic.trainable_variables, expected):
    assert np.allclose(np.array(w), e, atol=1e-5)


def test_polyak_averaging():
  agent = make_ddpg(tau=0.25)
  old = agent.critic_target.get_weights()
  s, a = np.ones((4, 3), np.float32), np.ones((4, 2), np.float32)
  zero = np.zeros(4, np.float32)
  agent.update(s, a, zero, s, zero)
  for t, o, w in zip(agent.critic_target.get_weights(), old,
                     agent.critic.get_weights()):
    assert np.allclose(t, 0.25 * w + 0.75 * o, atol=1e-6)


def test_ddpg_actions_respect_each_limit():
  agent = make_ddpg(noise_std=5.0)
  a = np.stack([agent.explore(np.ones(3, np.float32)) for _ in range(200)])
  assert a.shape == (200, 2)
  assert np.allclose(np.abs(a).max(axis=0), [2.0, 1.0])


def test_ou_noise_statistics():
  noise = OUActionNoise(2, std=0.2, theta=0.15, dt=0.05, seed=0)
  x = np.stack([noise() for _ in range(200_000)])[5000:]
  assert np.allclose(x.std(axis=0), 0.2 / np.sqrt(2 * 0.15), rtol=0.1)
  assert np.corrcoef(x[:-1, 0], x[1:, 0])[0, 1] > 0.95


# ---- PPO
def test_log_prob_and_kl_known_answer():
  rng = np.random.default_rng(0)
  m0, m1, l0, l1, a = rng.normal(size=(5, 7, 2)).astype(np.float32)
  s0 = np.exp(l0)
  expected = (-0.5 * ((a - m0) / s0)**2 - l0 - 0.5 * np.log(2 * np.pi)).sum(1)
  assert np.allclose(log_prob(a, m0, l0), expected, atol=1e-4)
  assert np.allclose(kl_divergence(m0, l0, m0, l0), 0.0, atol=1e-5)
  # Monte Carlo estimate of E_0[log p0 - log p1]
  x = m0[:1] + s0[:1] * rng.normal(size=(200_000, 2)).astype(np.float32)
  mc = np.mean(np.array(log_prob(x, m0[:1], l0[:1]) - log_prob(x, m1[:1], l1[:1])))
  assert np.array(kl_divergence(m0, l0, m1, l1))[0] == pytest.approx(mc, rel=0.03)


def test_gae_matches_the_definition():
  rng, n, g, lam = np.random.default_rng(0), 9, 0.9, 0.8
  r, v, v2 = rng.normal(size=(3, n)).astype(np.float32)
  term, ended = np.zeros(n), np.zeros(n)
  term[3] = ended[3] = 1        # episode 1 terminates
  ended[6] = 1                  # episode 2 is truncated
  delta = r + g * (1 - term) * v2 - v
  last = [3, 3, 3, 3, 6, 6, 6, 8, 8]
  expected = [sum((g * lam)**(k - t) * delta[k] for k in range(t, last[t] + 1))
              for t in range(n)]
  assert np.allclose(gae(r, v, v2, term, ended, g, lam), expected, atol=1e-5)


def test_gae_with_lambda_one_gives_the_return():
  r, v = np.ones(5, np.float32), np.arange(5, dtype=np.float32)
  end = np.array([0, 0, 0, 0, 1.0])
  adv = gae(r, v, np.append(v[1:], 9), end, end, 0.9, 1.0)
  assert np.allclose(adv + v, discounted_returns(r, 0.9))


@pytest.mark.parametrize("method", ["clip", "penalty"])
def test_log_std_is_trained(method):
  """Regression: in the first edition log_std was never updated."""
  seed_everything(0)
  agent = PPOAgent(3, [2.0], method=method, seed=0)
  assert any(w is agent.policy.log_std
             for w in agent.policy.trainable_variables)
  train_ppo(gym.make("Pendulum-v1"), agent, 512, horizon=512)
  assert abs(float(agent.policy.log_std[0])) > 1e-4


def test_clipped_objective_has_no_gradient_beyond_the_clip_range():
  seed_everything(0)
  agent = PPOAgent(3, [2.0], epsilon=0.2, seed=0)
  s, a = np.ones((64, 3), np.float32), np.ones((64, 1), np.float32)
  mean, log_std = [x.numpy() for x in agent.policy(s)]
  before = agent.policy.get_weights()
  # old policy much less likely to choose a, so the ratio is > 1.2
  agent.update_policy(s, a, np.ones(64, np.float32), mean - 3, log_std, 0.0)
  assert all(np.allclose(x, y) for x, y in
             zip(before, agent.policy.get_weights()))
  agent.update_policy(s, a, -np.ones(64, np.float32), mean - 3, log_std, 0.0)
  assert not np.allclose(before[0], agent.policy.get_weights()[0])


def test_beta_adapts_to_the_kl_target():
  seed_everything(0)
  agent = PPOAgent(3, [2.0], method="penalty", beta=1.0, kl_target=1e-9,
                   epochs=1, seed=0)
  train_ppo(gym.make("Pendulum-v1"), agent, 256, horizon=256)
  assert agent.beta == 2.0
  agent.kl_target = 1e9
  train_ppo(gym.make("Pendulum-v1"), agent, 256, horizon=256)
  assert agent.beta == 1.0


def test_training_is_reproducible():
  def run(kind):
    seed_everything(1)
    if kind == "ddpg":
      return train_ddpg(gym.make("Pendulum-v1"),
                        DDPGAgent(3, [2.0], train_start=200, seed=1), 400, 1)
    if kind == "ppo":
      return train_ppo(gym.make("Pendulum-v1"), PPOAgent(3, [2.0], seed=1),
                       600, 300, 1)
    return train_reinforce(gym.make("CartPole-v1"),
                           REINFORCEAgent(4, 2, baseline=True, seed=1), 200, 1)
  for kind in ("reinforce", "ddpg", "ppo"):
    assert run(kind) == run(kind), kind


def test_validate_helper_used_by_chapter_7(capsys):
  from utils import validate
  class Agent:
    policy = staticmethod(lambda s: 0)
  validate(gym.make("CartPole-v1", max_episode_steps=5), Agent(), 2)
  assert "Average episodic steps:  5.0" in capsys.readouterr().out


def test_runs_with_another_number_of_steps_are_refused(tmp_path):
  import run_experiments
  path = tmp_path / "run.json"
  assert not run_experiments.is_done(path, 100)
  path.write_text('{"steps": 100}')
  assert run_experiments.is_done(path, 100)
  with pytest.raises(SystemExit):
    run_experiments.is_done(path, 200)
