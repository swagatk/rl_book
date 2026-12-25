"""Tests for the Chapter 8 code: python -m pytest chap08"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym
import keras
import numpy as np
import pytest
import tensorflow as tf

from sac import Actor, SACAgent, train_sac
from sac_utils import evaluate, make_env, seed_everything
from sac_value import SACValueAgent

SMALL = dict(hidden=(8,), batch_size=5)


class Counter(gym.Env):
  """The state counts the steps of the episode; reward = step number.
  Episodes end after 3 steps, by termination or truncation."""
  observation_space = gym.spaces.Box(0, 99, (1,), np.float32)
  action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

  def __init__(self, terminate):
    self.terminate = terminate

  def reset(self, seed=None, options=None):
    self.t = 0
    return np.zeros(1, np.float32), {}

  def step(self, action):
    self.t += 1
    end = self.t == 3
    return (np.full(1, self.t, np.float32), float(self.t),
            end and self.terminate, end and not self.terminate, {})


class Bandit(gym.Env):         # one step; the best action is 0.5
  observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
  action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

  def reset(self, seed=None, options=None):
    return np.ones(1, np.float32), {}

  def step(self, action):
    return (np.ones(1, np.float32), -10 * float((action[0] - 0.5)**2),
            True, False, {})


def weights_of(net):
  return [w.numpy().copy() for w in net.trainable_variables]


def random_batch(agent, n=5, n_states=3, seed=0):
  rng = np.random.default_rng(seed)
  f = lambda *shape: rng.normal(size=shape).astype(np.float32)
  return (f(n, n_states), np.tanh(f(n, agent.n_actions)), f(n),
          f(n, n_states), np.float32([0, 1, 0, 0, 1][:n]),
          f(n, agent.n_actions), f(n, agent.n_actions))


# ---- the policy
def constant_actor(mu, log_std):
  """An actor whose Gaussian does not depend on the state."""
  actor = Actor(1, 1, hidden=())
  actor(np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32))
  actor.net.set_weights([np.zeros((1, 2)), np.array([mu, log_std])])
  return actor


def test_log_prob_is_the_density_of_the_action():
  """The density over (-1, 1) must add up to 1, and agree with the share
  of sampled actions in an interval."""
  mu, log_std = 0.4, -0.5
  actor = constant_actor(mu, log_std)
  a = np.linspace(-0.99999, 0.99999, 200_001)
  eps = ((np.arctanh(a) - mu) / np.exp(log_std))[:, None].astype(np.float32)
  action, log_pi = actor(np.zeros((len(a), 1), np.float32), eps)
  assert np.allclose(action[:, 0], a, atol=1e-4)
  density = np.exp(log_pi.numpy().astype(float))
  assert np.trapezoid(density, a) == pytest.approx(1.0, abs=2e-3)
  noise = np.random.default_rng(0).normal(size=(200_000, 1))
  sample = actor(np.zeros((200_000, 1), np.float32),
                 noise.astype(np.float32))[0].numpy()
  inside = (a > 0) & (a < 0.5)
  share = np.mean((sample > 0) & (sample < 0.5))
  assert share == pytest.approx(np.trapezoid(density[inside], a[inside]),
                                abs=5e-3)


def test_log_prob_is_finite_at_the_limits():
  for mu in (-50.0, 50.0):
    a, log_pi = constant_actor(mu, 0.0)(np.zeros((1, 1), np.float32),
                                        np.zeros((1, 1), np.float32))
    assert abs(float(a[0, 0])) == pytest.approx(1.0)
    # log N(0) - log(1 - tanh^2 50) = -0.919 + 100 - 2 log 2
    assert float(log_pi[0]) == pytest.approx(
        -0.5 * np.log(2 * np.pi) + 100 - 2 * np.log(2), abs=1e-3)


def test_log_prob_adds_up_over_the_actions():
  seed_everything(0)
  actor = Actor(3, 2, hidden=())
  s, eps = np.ones((1, 3), np.float32), np.float32([[0.3, -1.2]])
  a, log_pi = actor(s, eps)
  out = actor.net(s).numpy()[0]
  mu, std = out[:2], np.exp(out[2:])
  u = mu + std * eps[0]
  expected = np.sum(-0.5 * eps[0]**2 - 0.5 * np.log(2 * np.pi) - np.log(std)
                    - np.log(1 - np.tanh(u)**2))
  assert np.allclose(a[0], np.tanh(u), atol=1e-6)
  assert float(log_pi[0]) == pytest.approx(expected, abs=1e-5)


# ---- the updates, compared with the equations of the chapter
@pytest.mark.parametrize("cls", [SACAgent, SACValueAgent])
def test_update_follows_the_equations(cls):
  seed_everything(0)
  agent = cls(3, 2, gamma=0.9, tau=0.1, **SMALL)
  lr = 0.01
  for name in ["actor", "critic", "alpha", "value"]:
    if hasattr(agent, name + "_optimizer"):
      setattr(agent, name + "_optimizer", keras.optimizers.SGD(lr))
  agent.log_alpha.assign(-0.7)
  alpha = np.exp(-0.7)
  # targets that differ from the networks they belong to
  for _, target in agent.pairs:
    target.set_weights([1.1 * w + 0.05 for w in target.get_weights()])
  s, a, r, s_next, d, eps, eps_next = random_batch(agent)
  old_targets = [weights_of(t) for _, t in agent.pairs]
  if cls is SACAgent:
    a_next, log_next = agent.actor(s_next, eps_next)
    q = np.minimum(*[t(s_next, a_next).numpy()
                     for t in agent.critic_targets])
    v_next = q - alpha * log_next.numpy()
  else:
    v_next = agent.value_target(s_next).numpy()[:, 0]
  y = np.float32(r + 0.9 * (1 - d) * v_next)
  expected_critics = []
  for critic in agent.critics:
    with tf.GradientTape() as tape:
      loss = tf.reduce_mean((critic(s, a) - y)**2)
    grads = tape.gradient(loss, critic.trainable_variables)
    expected_critics.append(
        [w - lr * g.numpy() for w, g in zip(weights_of(critic), grads)])
  old_actor = weights_of(agent.actor)
  old_value = weights_of(agent.value) if cls is SACValueAgent else None
  _, log_pi = agent.actor(s, eps)
  agent.update(s, a, r, s_next, d, eps, eps_next)
  for critic, expected in zip(agent.critics, expected_critics):
    for w, x in zip(weights_of(critic), expected):
      assert np.allclose(w, x, atol=1e-6)
  # temperature: d/d(log alpha) of -alpha * mean(log pi + H0)
  expected = -0.7 + lr * alpha * np.mean(log_pi.numpy() - 2.0)
  assert float(agent.log_alpha.numpy()) == pytest.approx(expected, abs=1e-6)
  # actor: put the old weights back and use the updated critics
  new_actor = weights_of(agent.actor)
  agent.actor.set_weights(old_actor)
  with tf.GradientTape() as tape:
    a_new, log_pi = agent.actor(s, eps)
    q = tf.minimum(agent.critics[0](s, a_new), agent.critics[1](s, a_new))
    loss = tf.reduce_mean(np.float32(alpha) * log_pi - q)
  grads = tape.gradient(loss, agent.actor.trainable_variables)
  for w0, g, w in zip(old_actor, grads, new_actor):
    assert np.allclose(w, w0 - lr * g.numpy(), atol=1e-6)
  if cls is SACValueAgent:     # V(s) learns the soft value of the same s
    new_value = weights_of(agent.value)
    agent.value.set_weights(old_value)
    target = (q - np.float32(alpha) * log_pi).numpy()
    with tf.GradientTape() as tape:
      loss = tf.reduce_mean((agent.value(s)[:, 0] - target)**2)
    grads = tape.gradient(loss, agent.value.trainable_variables)
    for w0, g, w in zip(old_value, grads, new_value):
      assert np.allclose(w, w0 - lr * g.numpy(), atol=1e-6)
    agent.value.set_weights(new_value)
  for (net, target), old in zip(agent.pairs, old_targets):
    for w, w_old, w_new in zip(weights_of(net), old, weights_of(target)):
      assert np.allclose(w_new, 0.1 * w + 0.9 * w_old, atol=1e-6)


def test_temperature_moves_towards_the_target_entropy():
  for log_std, sign in [(-5.0, 1), (0.0, -1)]:   # entropy too low, too high
    seed_everything(0)
    agent = SACAgent(1, 1, **SMALL)
    agent.actor.net.layers[-1].set_weights(
        [np.zeros((8, 2)), np.array([0.0, log_std])])
    s, a, r, s2, d, e1, e2 = random_batch(agent, n_states=1)
    agent.update(s, a, r, s2, d, e1, e2)
    assert np.sign(agent.log_alpha.numpy()) == sign


def test_the_critics_start_differently():
  agent = SACAgent(3, 1, **SMALL)
  first, second = [weights_of(c)[0] for c in agent.critics]
  assert not np.allclose(first, second)


# ---- interaction with the environment
@pytest.mark.parametrize("terminate", [True, False])
def test_truncation_is_not_treated_as_termination(terminate):
  agent = SACAgent(1, 1, train_start=100, **SMALL)
  end_steps, scores, alphas = train_sac(Counter(terminate), agent, 7)
  assert end_steps == [3, 6] and scores == [6.0, 6.0] and len(alphas) == 2
  seen = [(float(m[0][0]), float(m[3][0]), bool(m[4]))
          for m in (agent.memory[i] for i in range(4))]
  assert seen == [(0, 1, False), (1, 2, False), (2, 3, terminate),
                  (0, 1, False)]


def test_random_actions_come_first_and_training_starts_on_time():
  seed_everything(0)
  agent = SACAgent(1, 1, train_start=50, **SMALL)
  calls = []
  update = agent.update
  agent.update = lambda *batch: calls.append(len(agent.memory)) or update(
      *batch)
  train_sac(Counter(False), agent, 60)
  assert calls == list(range(50, 61))
  first = np.array([agent.memory[i][1][0] for i in range(50)])
  assert first.min() < -0.8 and first.max() > 0.8


def test_greedy_has_no_noise():
  agent = SACAgent(3, 2, **SMALL)
  s = np.ones(3, np.float32)
  mu = agent.actor.net(s[None]).numpy()[0, :2]
  assert np.allclose(agent.greedy(s), np.tanh(mu), atol=1e-6)
  assert np.array_equal(agent.greedy(s), agent.greedy(s))


def test_make_env_scales_the_actions():
  ours, plain = make_env("Pendulum-v1"), gym.make("Pendulum-v1")
  assert ours.action_space.low == -1 and ours.action_space.high == 1
  ours.reset(seed=0), plain.reset(seed=0)
  a = ours.step(np.float32([0.5]))
  b = plain.step(np.float32([1.0]))        # the limit is 2
  assert np.allclose(a[0], b[0]) and a[1] == pytest.approx(b[1])


def test_the_robot_agent_sees_the_goal():
  """Regression: the first edition left the goal out of the state."""
  pytest.importorskip("gymnasium_robotics")
  env = make_env("FetchReachDense-v4")
  state, _ = env.reset(seed=0)
  raw = env.unwrapped._get_obs()
  assert state.shape == (16,)
  for key in ["achieved_goal", "desired_goal", "observation"]:
    parts = np.lib.stride_tricks.sliding_window_view(state, len(raw[key]))
    assert np.isclose(parts, raw[key]).all(axis=1).any(), key
  hidden = make_env("FetchReachDense-v4", hide_goal=True)
  assert np.allclose(hidden.reset(seed=0)[0], raw["observation"])


def test_evaluate_is_repeatable_and_counts_successes():
  env = make_env("Pendulum-v1")
  a = evaluate(env, lambda s: np.zeros(1, np.float32), 2)
  assert a == evaluate(env, lambda s: np.zeros(1, np.float32), 2)
  assert a["success_rate"] is None

  class Success(Counter):
    def step(self, action):
      return (*super().step(action)[:4], {"is_success": self.t == 3})
  assert evaluate(Success(False), lambda s: None, 2)["success_rate"] == 1.0


class Recorder(Counter):
  """Remembers the seeds given to reset."""
  def __init__(self):
    super().__init__(terminate=False)
    self.seeds = []

  def reset(self, seed=None, options=None):
    self.seeds.append(seed)
    return super().reset()


def test_seeds_reach_the_environment():
  env = Recorder()
  evaluate(env, lambda s: None, 3, seed=50)
  assert env.seeds == [50, 51, 52]       # another start in every episode
  env = Recorder()
  train_sac(env, SACAgent(1, 1, train_start=100, **SMALL), 4, seed=7)
  assert env.seeds == [7, None]


@pytest.mark.parametrize("cls", [SACAgent, SACValueAgent])
def test_targets_start_as_copies_and_lr_is_used(cls):
  agent = cls(3, 2, lr=0.02, **SMALL)
  assert len(agent.pairs) == (2 if cls is SACAgent else 1)
  for net, target in agent.pairs:
    assert net is not target
    for w, w_target in zip(weights_of(net), weights_of(target)):
      assert np.array_equal(w, w_target)
  optimizers = [v for k, v in vars(agent).items() if k.endswith("_optimizer")]
  assert len(optimizers) == (3 if cls is SACAgent else 4)
  for optimizer in optimizers:
    assert float(optimizer.learning_rate) == pytest.approx(0.02)


def test_noise_after_the_random_actions():
  """The agent still explores, and the actor and the critics' target do
  not share their noise."""
  agent = SACAgent(1, 1, train_start=5, **SMALL)
  noise = []
  agent.update = lambda *batch: noise.append(batch[-2:])
  train_sac(Counter(False), agent, 6)
  state = np.zeros(1, np.float32)
  actions = np.array([agent.explore(state)[0] for _ in range(20)])
  assert actions.std() > 0.1 and np.abs(actions).max() <= 1
  assert len(noise) == 2
  assert not np.allclose(*noise[0]) and not np.allclose(noise[0][0],
                                                        noise[1][0])


@pytest.mark.parametrize("experiment,method,cls,n_states", [
    ("pendulum", "SAC", SACAgent, 3),
    ("pendulum", "SAC with a value network", SACValueAgent, 3),
    ("fetch", "SAC", SACAgent, 16),
    ("fetch", "SAC, goal hidden", SACAgent, 10)])
def test_each_method_trains_the_right_agent(monkeypatch, tmp_path, experiment,
                                            method, cls, n_states):
  if experiment == "fetch":
    pytest.importorskip("gymnasium_robotics")
  import run_experiments
  import sac
  import sac_utils
  seen = []

  def fake_train(env, agent, steps, seed):
    seen.append((type(agent), env.observation_space.shape, steps, seed))
    return [1], [0.0], [1.0]
  monkeypatch.setattr(sac, "train_sac", fake_train)
  monkeypatch.setattr(sac_utils, "evaluate",
                      lambda *args: dict(mean_return=0.0))
  for name in ["set_intra_op_parallelism_threads",
               "set_inter_op_parallelism_threads"]:
    # TensorFlow is already running here and would refuse the change
    monkeypatch.setattr(tf.config.threading, name, lambda n: None)
  out = tmp_path / "run.json"
  run_experiments.one_run((experiment, method, 3, 40, out))
  assert seen == [(cls, (n_states,), 40, 3)]
  saved = json.loads(out.read_text())
  assert (saved["method"], saved["seed"]) == (method, 3)
  assert saved["provenance"]["threads"] == 1


@pytest.mark.slow
@pytest.mark.parametrize("cls", [SACAgent, SACValueAgent])
def test_sac_solves_a_small_problem(cls):
  """The best action is 0.5, and the entropy must settle at its target.
  The rewards are scaled by 10: with small rewards, the temperature needs
  many more steps to fall to its final value."""
  seed_everything(0)
  agent = cls(1, 1, hidden=(32,), lr=3e-3, batch_size=64, train_start=200)
  train_sac(Bandit(), agent, 4000)
  assert agent.greedy(np.ones(1, np.float32))[0] == pytest.approx(0.5,
                                                                 abs=0.1)
  _, log_pi = agent.actor(np.ones((5000, 1), np.float32), agent.noise(5000))
  assert -np.mean(log_pi) == pytest.approx(-1.0, abs=0.2)


def test_runs_with_other_steps_or_settings_are_refused(tmp_path):
  import run_experiments
  path = tmp_path / "run.json"
  settings = run_experiments.all_settings("fetch")
  assert settings["target_entropy"] == "-number of actions"
  assert {"lr", "gamma", "tau", "batch_size", "hidden"} <= set(settings)
  assert not run_experiments.is_done(path, 100, settings)
  path.write_text(json.dumps(dict(steps=100, settings=settings)))
  assert run_experiments.is_done(path, 100, settings)
  for steps, other in [(200, settings), (100, dict(settings, lr=1.0))]:
    with pytest.raises(SystemExit):
      run_experiments.is_done(path, steps, other)
