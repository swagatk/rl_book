"""Tests for the Chapter 9 code: python -m pytest chap09"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym
import numpy as np
import pytest
import tensorflow as tf

from dreamer import DreamerAgent, SequenceBuffer, train_dreamer
from dynamics import EnsembleModel
from dynaq import DynaQAgent, SamplingDynaQAgent
from mb_utils import evaluate_agent, make_env, seed_everything
from planner import PlanningAgent, train_planner
from rssm import Categorical, Gaussian, WorldModel

TINY = dict(hidden=(8,), batch=2, length=4, horizon=3, train_start=20,
            n_h=8)


@pytest.fixture
def eager():
  """Compiling the large graphs takes longer than the test itself."""
  tf.config.run_functions_eagerly(True)
  yield
  tf.config.run_functions_eagerly(False)


# ---- Dyna-Q
class Chain(gym.Env):
  """States 0, 1, 2 in a row; action 1 moves right, reward 1 at the end."""
  observation_space = gym.spaces.Discrete(3)
  action_space = gym.spaces.Discrete(2)

  def reset(self, seed=None, options=None):
    self.s = 0
    return 0, {}

  def step(self, action):
    self.s = self.s + 1 if action == 1 else self.s
    end = self.s == 2
    return self.s, float(end), end, False, {}


def test_dynaq_without_planning_is_q_learning():
  from qlearn import QLearningAgent
  a = DynaQAgent(Chain(), n_planning=0, seed=3)
  b = QLearningAgent(Chain(), seed=3)
  assert a.train(20) == b.train(20)
  assert np.array_equal(a.Q, b.Q)


@pytest.mark.parametrize("cls", [DynaQAgent, SamplingDynaQAgent])
def test_planning_spreads_a_reward(cls):
  """One pass through the chain, by hand: Q-learning only learns the last
  step, Dyna-Q also learns the first one from its model."""
  for n, first in [(0, False), (200, True)]:
    agent = cls(Chain(), n_planning=n, alpha=0.5, gamma=0.9)
    agent.update(0, 1, 0.0, 1, False)
    agent.update(1, 1, 1.0, 2, True)
    assert (agent.Q[0, 1] > 0) == first
    if first:                  # converged: Q(1,1) = 1, Q(0,1) = 0.9
      assert agent.Q[1, 1] == pytest.approx(1.0, abs=1e-6)
      assert agent.Q[0, 1] == pytest.approx(0.9, abs=1e-6)
  assert agent.Q[2].sum() == 0 and set(agent.pairs) == {(0, 1), (1, 1)}


def test_the_two_models_of_a_random_outcome():
  last = DynaQAgent(Chain(), n_planning=0)
  every = SamplingDynaQAgent(Chain(), n_planning=0)
  for i in range(100):
    for agent in (last, every):
      agent.learn_model(0, 0, (float(i % 4 == 0), 1, False))
  assert last.predict(0, 0)[0] == 0.0
  draws = [every.predict(0, 0)[0] for _ in range(4000)]
  assert np.mean(draws) == pytest.approx(0.25, abs=0.03)


# ---- the learned model and the planner
def linear_world(n=2000, seed=0):
  rng = np.random.default_rng(seed)
  s, a = rng.normal(size=(n, 2)), rng.uniform(-1, 1, (n, 1))
  s_next = s + 0.1 * np.stack([s[:, 1], 3 * a[:, 0]], axis=1) + 5.0
  return s, a, 20 * a[:, 0] - s[:, 0], s_next


def test_model_learns_a_linear_world():
  seed_everything(0)
  model = EnsembleModel(2, 1, n_models=2, hidden=(32,), lr=3e-3)
  model.fit(*linear_world(), n_updates=1500)
  s, a, r, s_next = [np.float32(x) for x in linear_world(200, seed=1)]
  for k in range(2):
    pred, reward = model.predict(k, s, a)
    # much better than "nothing changes" and the mean reward
    assert np.mean((pred - s_next)**2) < 1e-2 * np.mean((s - s_next)**2)
    assert np.mean((reward - r)**2) < 1e-2 * np.var(r)
  assert not np.allclose(model.nets[0].get_weights()[0],
                         model.nets[1].get_weights()[0])


class KnownModel:
  """s moves by a / 10; the reward is -(s - 0.35)^2 after the step."""
  n_models = 1

  def predict(self, k, s, a):
    s = s + 0.1 * a
    return s, -(s[:, 0] - 0.35)**2


def test_planner_finds_the_best_plan():
  agent = PlanningAgent(1, 1, horizon=6, n_samples=400, n_elites=20,
                        n_iterations=8)
  agent.model = KnownModel()
  s = np.zeros(1)
  plan = [agent.act(s)[0]] + list(agent.mean[:2, 0])
  assert np.allclose(plan, 1.0, atol=0.1)        # full speed at first
  for _ in range(6):
    s = s + 0.1 * agent.act(s)
  assert s[0] == pytest.approx(0.35, abs=0.03)


def test_planned_returns_add_up_the_rewards():
  agent = PlanningAgent(1, 1, horizon=2)
  agent.model = KnownModel()
  value = agent.returns(tf.zeros(1), tf.constant([[[1.0], [-0.5]]]))
  assert float(value[0]) == pytest.approx(-(0.25**2 + 0.3**2), abs=1e-6)


# ---- the latent variables
def test_gaussian_kl_and_sample():
  z = Gaussian(2)
  raw = np.log(np.exp(1.0 - 0.1) - 1)          # gives std = 1
  p = tf.constant([[1.0, 0.0, raw, raw]], tf.float32)
  q = tf.constant([[0.0, 0.0, raw, raw]], tf.float32)
  assert float(z.kl(p, q)[0]) == pytest.approx(0.5, abs=1e-5)
  assert float(z.kl(p, p)[0]) == pytest.approx(0.0, abs=1e-6)
  sample = z.sample(p, tf.constant([[2.0, -1.0]]))
  assert np.allclose(sample, [[3.0, -1.0]], atol=1e-5)


def test_categorical_sample_kl_and_gradient():
  z, n = Categorical(1, 3), 20_000
  params = tf.math.log([[0.2, 0.5, 0.3]])
  noise = z.noise(np.random.default_rng(0), n)
  sample = z.sample(tf.repeat(params, n, axis=0), noise).numpy()
  assert np.allclose(np.sort(sample, axis=1), [0, 0, 1], atol=1e-6)
  probs = 0.99 * np.array([0.2, 0.5, 0.3]) + 0.01 / 3
  assert np.allclose(sample.mean(axis=0), probs, atol=0.015)
  other = tf.math.log([[1 / 3] * 3])
  expected = np.sum(probs * np.log(probs * 3))
  assert float(z.kl(params, other)[0]) == pytest.approx(expected, abs=1e-5)
  with tf.GradientTape() as tape:
    tape.watch(params)
    y = z.sample(params, noise[:1])[0, 0]
  assert np.abs(tape.gradient(y, params)).max() > 0.01


@pytest.mark.parametrize("latent", [Gaussian(4), Categorical(2, 3)])
def test_the_prior_does_not_see_the_observation(latent):
  world = WorldModel(2, 1, latent, n_h=8, hidden=(8,))
  start, a = world.start(1), tf.ones((1, 1))
  eps = latent.noise(np.random.default_rng(0), 1)
  h, _ = world.imagine(start, a, eps)
  (h1, z1), p1 = world.observe(start, a, tf.zeros((1, 2)), eps)
  (h2, z2), p2 = world.observe(start, a, tf.ones((1, 2)), eps)
  assert np.allclose(h, h1) and np.allclose(h, h2)
  assert not np.allclose(p1, p2)


def test_an_episode_does_not_leak_into_the_next():
  """After `first`, the latent state must not depend on the past."""
  latent = Gaussian(4)
  world = WorldModel(2, 1, latent, n_h=8, hidden=(8,))
  rng = np.random.default_rng(0)
  obs = rng.normal(size=(1, 5, 2)).astype(np.float32)
  action = rng.normal(size=(1, 5, 1)).astype(np.float32)
  first = np.float32([[1, 0, 0, 1, 0]])
  reward, eps = np.zeros((1, 5), np.float32), latent.noise(rng, 1, 5)
  states = []
  for change in (0.0, 1.0):    # another past
    o = obs.copy()
    o[:, :3] += change
    states.append(world.sequence_loss(o, action + change * first[..., None],
                                      reward, first, eps)[1][0].numpy())
  assert not np.allclose(states[0][2], states[1][2])
  assert np.allclose(states[0][3:], states[1][3:])


# ---- the agent
def test_lambda_returns_by_hand():
  agent = DreamerAgent(2, 1, gamma=0.5, lam=0.5, **TINY)
  r = [tf.constant([x]) for x in (1.0, 2.0, 3.0)]
  v = [tf.constant([x]) for x in (10.0, 20.0, 40.0)]
  g3 = 3 + 0.5 * 40
  g2 = 2 + 0.5 * (0.5 * 20 + 0.5 * g3)
  g1 = 1 + 0.5 * (0.5 * 10 + 0.5 * g2)
  assert np.allclose(agent.lambda_returns(r, v)[:, 0], [g1, g2, g3])


def test_buffer_returns_sequences_in_order():
  memory = SequenceBuffer(1, 1, size=50)
  for i in range(30):
    memory.add(i, -i, 2 * i, i % 10 == 0)
  obs, action, reward, first = memory.sample(64, 5)
  assert obs.shape == (64, 5, 1) and reward.shape == first.shape == (64, 5)
  assert np.all(np.diff(obs[..., 0], axis=1) == 1)
  assert np.array_equal(action, -obs)
  assert np.array_equal(reward, 2 * obs[..., 0])
  assert np.array_equal(first, obs[..., 0] % 10 == 0)
  assert obs.min() == 0 and obs.max() == 29      # no empty rows


class Recorder(gym.Env):
  """The observation is the number of the step; the reward is 10 times
  the action that was just taken. Episodes are cut off after 5 steps."""
  observation_space = gym.spaces.Box(-9, 9, (1,), np.float32)
  action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

  def reset(self, seed=None, options=None):
    self.t = 0
    return np.zeros(1, np.float32), {}

  def step(self, action):
    self.t += 1
    return (np.full(1, self.t, np.float32), 10 * float(action[0]), False,
            self.t == 5, {})


def test_dreamer_stores_the_action_before_each_observation():
  agent = DreamerAgent(1, 1, **TINY)
  end_steps, scores, _ = train_dreamer(Recorder(), agent, 12)
  obs, action, reward, first = [x[:agent.memory.n, 0]
                                for x in agent.memory.data]
  assert list(obs) == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2]
  assert list(np.flatnonzero(first)) == [0, 6, 12]
  assert np.allclose(reward, action) and np.all(action[[0, 6, 12]] == 0)
  assert end_steps == [5, 10]
  assert scores[0] == pytest.approx(10 * action[1:6].sum(), abs=1e-4)


def test_each_loss_trains_only_its_own_network(eager):
  seed_everything(0)
  agent = DreamerAgent(1, 1, tau=0.5, **TINY)
  train_dreamer(Recorder(), agent, 15)
  nets = [agent.world, agent.actor, agent.critic]
  weights = lambda: [[w.numpy().copy() for w in n.trainable_variables]
                     for n in nets]
  optimizers = agent.optimizers
  for i in range(3):
    before = weights()
    # the other two optimisers do nothing
    agent.apply = lambda opt, tape, loss, net: (
        DreamerAgent.apply(agent, opt, tape, loss, net)
        if opt is optimizers[i] else None)
    agent.learn()
    for j, (old, new) in enumerate(zip(before, weights())):
      changed = [not np.array_equal(x, y) for x, y in zip(old, new)]
      assert all(changed) if i == j else not any(changed), (i, j)


@pytest.mark.slow
def test_actor_gradient_follows_the_model(eager):
  """If the imagined reward grows with the action, the action must grow."""
  seed_everything(0)
  agent = DreamerAgent(1, 1, lr_agent=0.01, entropy=0.0, **TINY)
  train_dreamer(Recorder(), agent, 15)

  class RewardIsAction:          # keeps the action in the state h
    n_h = 8

    def imagine(self, state, action, noise):
      return tf.repeat(action, 8, axis=1), state[1]

    def reward(self, x):
      return x[:, :1]
  world = agent.world
  agent.world = RewardIsAction()
  agent.world.sequence_loss = world.sequence_loss
  agent.world.trainable_variables = world.trainable_variables
  for _ in range(60):
    agent.learn()
  x = np.zeros((1, 8 + agent.latent.size), np.float32)
  assert float(agent.actor(x, np.zeros((1, 1), np.float32))[0][0, 0]) > 0.5


def test_dreamer_remembers_within_an_episode():
  agent = DreamerAgent(1, 1, **TINY)
  state = np.ones(1, np.float32)
  agent.act(state)
  h1 = agent.state[0].numpy()
  agent.act(state)
  assert not np.allclose(h1, agent.state[0])
  agent.reset()
  assert np.all(agent.state[0] == 0) and np.all(agent.last_action == 0)


# ---- the memory of the agents is cleared at the start of every episode
def count_resets(agent):
  agent.n_resets, reset = 0, agent.reset

  def counted():
    agent.n_resets += 1
    reset()
  agent.reset = counted
  return agent


def test_agents_are_reset_in_every_episode():
  agent = count_resets(DreamerAgent(1, 1, **TINY))
  evaluate_agent(Recorder(), agent, 3)
  assert agent.n_resets == 3
  agent = count_resets(DreamerAgent(1, 1, **TINY))
  train_dreamer(Recorder(), agent, 12)           # two episodes and a part
  assert agent.n_resets == 3
  agent = count_resets(PlanningAgent(1, 1, updates_per_episode=1))
  agent.plan = lambda s, mean, noise: tf.zeros((20, 1))
  train_planner(Recorder(), agent, 3)
  assert agent.n_resets == 3


def test_the_next_plan_starts_from_the_shifted_plan():
  agent, seen = PlanningAgent(1, 1, horizon=3), []

  def plan(s, mean, noise):
    seen.append(mean[:, 0].tolist())
    return tf.constant([[1.0], [2.0], [3.0]])
  agent.plan = plan
  assert agent.act(np.zeros(1))[0] == 1.0
  agent.act(np.zeros(1))
  assert seen == [[0, 0, 0], [2, 3, 0]]


def test_a_full_buffer_is_refused():
  memory = SequenceBuffer(1, 1, size=2)
  memory.add(0, 0, 0, 1)
  memory.add(0, 0, 0, 0)
  with pytest.raises(RuntimeError):
    memory.add(0, 0, 0, 0)


# ---- the losses of Dreamer
def one_step(world, reward):
  """The three parts of the loss for one step at the start of an episode."""
  one = np.ones((3, 1), np.float32)
  eps = world.latent.noise(np.random.default_rng(0), 3, 1)
  return world.sequence_loss(np.ones((3, 1, 2), np.float32), one[..., None],
                             reward * one, one, eps)[2]


def test_the_reward_of_a_first_step_is_ignored():
  world = WorldModel(2, 1, Gaussian(4), n_h=8, hidden=(8,))
  assert float(one_step(world, 0.0)[1]) == float(one_step(world, 9.0)[1]) == 0


def test_kl_balancing_and_free_nats():
  """0.8 of the KL gradient goes to the prior, 0.2 to the posterior."""
  seed_everything(0)
  world = WorldModel(2, 1, Gaussian(4), n_h=8, hidden=(8,), free_nats=0.0)
  nets = [world.prior, world.posterior]
  with tf.GradientTape(persistent=True) as tape:
    kl = one_step(world, 0.0)[2]
    h = world.recur(world.start(3), tf.zeros((3, 1)))
    plain = tf.reduce_mean(world.latent.kl(
        world.posterior(tf.concat([h, tf.ones((3, 2))], 1)), world.prior(h)))
  assert float(kl) == pytest.approx(float(plain), rel=1e-5)
  for net, share in zip(nets, (0.8, 0.2)):
    g, g_plain = [tape.gradient(x, net.trainable_variables)
                  for x in (kl, plain)]
    for a, b in zip(g, g_plain):
      assert np.allclose(a, share * b, atol=1e-6)
    assert max(np.abs(b).max() for b in g_plain) > 1e-4
  world.free_nats = 100.0
  with tf.GradientTape() as tape:
    kl = one_step(world, 0.0)[2]
  assert float(kl) == pytest.approx(100.0)
  assert not np.any(tape.gradient(kl, nets[0].trainable_variables[-1]))


def test_the_critic_learns_the_return_of_the_same_state(eager):
  """In this world, h counts the imagined steps. Reward: 1 + h of the state
  that was reached; value of the target critic: 10 h."""
  agent = DreamerAgent(1, 1, gamma=0.5, lam=0.5, **TINY)
  g, returns = 10.0 * 3, []
  for h in (3, 2, 1):
    g = 1 + h + 0.5 * (0.5 * 10 * h + 0.5 * g)
    returns.insert(0, g)

  class Net:
    trainable_variables = []

    def __init__(self, function):
      self.function = function

    def __call__(self, x):
      return self.function(x)

  class Counting(Net):
    def __init__(self):
      pass

    def sequence_loss(self, *args):
      return 0.0, (tf.zeros((8, 8)), tf.zeros((8, agent.latent.size))), []

    def imagine(self, state, action, noise):
      return state[0] + 1.0, state[1]

    def reward(self, x):
      return 1.0 + x[:, :1]
  seen, losses = [], []

  def critic(x):
    seen.append(x[:, 0].numpy().astype(int))
    return tf.gather(tf.constant(returns, tf.float32), seen[-1])[:, None]
  agent.world, agent.critic = Counting(), Net(critic)
  agent.critic_target = Net(lambda x: 10.0 * x[:, :1])
  agent.apply = lambda opt, tape, loss, net: losses.append(float(loss))
  zeros = np.zeros((3, 8, 1), np.float32)
  agent.update(None, None, None, None, None, zeros, zeros)
  assert np.array_equal(seen[0], np.repeat([0, 1, 2], 8))
  assert losses[2] == pytest.approx(0.0, abs=1e-9)


# ---- environments and experiments
def test_hidden_velocity():
  full, part = make_env("Pendulum-v1"), make_env("Pendulum-v1", True)
  a, b = full.reset(seed=1)[0], part.reset(seed=1)[0]
  assert part.observation_space.shape == (2,) and np.array_equal(a[:2], b)
  assert np.array_equal(full.step([0.5])[0][:2], part.step([0.5])[0])


def test_planner_refuses_terminal_states():
  class Ends(Recorder):
    def step(self, action):
      return np.zeros(1, np.float32), 0.0, True, False, {}
  with pytest.raises(AssertionError):
    train_planner(Ends(), PlanningAgent(1, 1), 1)
  with pytest.raises(AssertionError):
    train_dreamer(Ends(), DreamerAgent(1, 1, **TINY), 5)


def test_two_observations_show_the_velocity():
  env = make_env("Pendulum-v1", hide_velocity=True, n_stack=2)
  first = env.reset(seed=1)[0]
  second = env.step(np.float32([0.5]))[0]
  assert first.shape == (4,) and np.array_equal(first[:2], first[2:])
  assert np.array_equal(second[:2], first[2:])    # oldest first
  assert not np.array_equal(second[2:], first[2:])


def test_the_true_model_is_the_environment():
  from run_experiments import TruePendulum, model_errors
  env, rng = make_env("Pendulum-v1"), np.random.default_rng(0)
  s, _ = env.reset(seed=0)
  for _ in range(100):
    a = rng.uniform(-1, 1, 1).astype(np.float32)
    s2, r, *_ = env.step(a)
    pred, reward = TruePendulum().predict(0, tf.constant(s[None]), a[None])
    assert np.allclose(pred[0], s2, atol=1e-4)
    assert float(reward[0]) == pytest.approx(r, abs=1e-3)
    s = s2
  errors = model_errors(TruePendulum(), n=3, horizon=5)
  assert max(errors["free"] + errors["one_step"]) < 0.05

  class Off(TruePendulum):         # one degree too much in every step
    def predict(self, k, s, a):
      s, r = super().predict(k, s, a)
      d, c, n = np.radians(1.0), s[:, 0], s[:, 1]
      return tf.stack([c * np.cos(d) - n * np.sin(d),
                       n * np.cos(d) + c * np.sin(d), s[:, 2]], 1), r
  errors = model_errors(Off(), n=5, horizon=5)
  assert np.allclose(errors["one_step"], 1.0, atol=0.05)
  assert np.all(np.diff(errors["free"]) > 0.9)    # the errors add up


def test_saved_runs_with_other_settings_are_refused(tmp_path):
  import run_experiments as run
  path, plan = tmp_path / "run.json", run.planned("taxi", "Q-learning")
  assert not run.is_done(path, plan)
  path.write_text(json.dumps(dict(plan=plan)))
  assert run.is_done(path, plan)
  with pytest.raises(SystemExit):
    run.is_done(path, run.planned("taxi", "Dyna-Q, 5 planning updates"))


def test_search_settings_reach_the_planner(monkeypatch):
  import mb_utils
  import run_experiments
  seen = []
  monkeypatch.setattr(mb_utils, "evaluate_agent", lambda env, agent, *a: (
      seen.append(agent), dict(mean_return=0.0, returns=[]))[1])
  for name in ["set_intra_op_parallelism_threads",
               "set_inter_op_parallelism_threads"]:
    monkeypatch.setattr(tf.config.threading, name, lambda n: None)
  for experiment, method, iterations, horizon in [
      ("pendulum", "Planning, true model", 3, 20),
      ("search", "Planning, true model, 10 iterations", 10, 20),
      ("search", "Planning, true model, 40 steps ahead", 3, 40)]:
    result = run_experiments.deep_run(experiment, method, 0)
    agent = seen.pop()
    assert type(agent.model).__name__ == "TruePendulum"
    assert agent.noise_shape == (iterations, 100, horizon, 1)
    assert agent.mean.shape == (horizon, 1)
    assert result["settings"]["n_iterations"] == iterations
    assert result["settings"]["horizon"] == horizon


@pytest.mark.parametrize("experiment,method,cls,n_states", [
    ("pendulum", "Planning, five networks", "PlanningAgent", 3),
    ("pendulum", "Planning, one network", "PlanningAgent", 3),
    ("search", "Planning, one network, 10 iterations", "PlanningAgent", 3),
    ("pendulum", "SAC", "SACAgent", 3),
    ("hidden", "SAC", "SACAgent", 2),
    ("hidden", "SAC, two observations", "SACAgent", 4),
    ("hidden", "Dreamer, Gaussian", "DreamerAgent", 2),
    ("hidden", "Dreamer, categorical", "DreamerAgent", 2)])
def test_each_method_trains_the_right_agent(monkeypatch, experiment, method,
                                            cls, n_states):
  import dreamer
  import mb_utils
  import planner
  import run_experiments
  import sac
  seen = []

  def fake(env, agent, steps, seed, *rest):
    seen.append((type(agent).__name__, env.observation_space.shape[0], steps,
                 seed, agent))
    return [1], [0.0], [[1.0, 1.0, 1.0]] * 50
  monkeypatch.setattr(sac, "train_sac", fake)
  monkeypatch.setattr(dreamer, "train_dreamer", fake)
  monkeypatch.setattr(planner, "train_planner", lambda *a: fake(*a)[:2])
  for name in ["evaluate", "evaluate_agent"]:
    monkeypatch.setattr(mb_utils, name, lambda *a: dict(mean_return=0.0,
                                                        returns=[]))
  for name in ["set_intra_op_parallelism_threads",
               "set_inter_op_parallelism_threads"]:
    monkeypatch.setattr(tf.config.threading, name, lambda n: None)
  result = run_experiments.deep_run(experiment, method, 3)
  *found, agent = seen[0]
  steps = 10 if "Planning" in method else 10_000
  assert found == [cls, n_states, steps, 3]
  if "Planning" in method:
    assert agent.model.n_models == (1 if "one" in method else 5)
    assert result["settings"]["n_models"] == agent.model.n_models
    assert agent.noise_shape[0] == (10 if experiment == "search" else 3)
  if "Dreamer" in method:
    assert type(agent.latent).__name__ in method.replace("cat", "Cat")
