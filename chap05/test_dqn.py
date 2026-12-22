"""Tests for the Chapter 5 code: python -m pytest chap05"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym
import numpy as np
import pytest

from dqn_utils import evaluate, seed_everything
from buffer import PrioritisedReplayBuffer, ReplayBuffer, SumTree, unpack
from dqn import DQNAgent, DQNPERAgent, dense_q_network, train
from mountain_car import EnergyShaping, energy


# ---- buffers
def test_replay_buffer_overwrites_the_oldest():
  buf = ReplayBuffer(3, seed=0)
  for i in range(5):
    buf.add((i,))
    assert len(buf) == min(i + 1, 3)
  assert sorted(x[0] for x in buf.buffer) == [2, 3, 4]
  assert {x[0] for x in buf.sample(200)} == {2, 3, 4}
  with pytest.raises(IndexError):
    buf[3]


def test_sample_never_returns_empty_slots():
  buf = ReplayBuffer(100, seed=0)
  for i in range(4):
    buf.add((i,))
  assert {x[0] for x in buf.sample(300)} == {0, 1, 2, 3}


def test_sample_unpacked_shapes_used_by_chapter_8():
  buf = ReplayBuffer(10, seed=0)
  for i in range(10):
    buf.add((np.ones(3) * i, np.ones(2) * i, float(i), np.ones(3), i % 2))
  s, a, r, s2, d = buf.sample_unpacked((3,), (2,), 4)
  assert (s.shape, a.shape, r.shape, s2.shape, d.shape) == \
      ((4, 3), (4, 2), (4, 1), (4, 3), (4, 1))
  assert np.array_equal(s[:, 0], r[:, 0]) and np.array_equal(a[:, 1], r[:, 0])


def test_sum_tree_worked_example_in_the_book():
  tree = SumTree(4)
  for data, p in [(1, 0.5), (2, 0.3), (3, 0.7), (4, 0.2)]:
    tree.add(p, data)
  assert np.allclose(tree.tree, [1.7, 0.8, 0.9, 0.5, 0.3, 0.7, 0.2])
  assert tree.get_leaf(0.7)[0] == 4 and tree.get_leaf(0.7)[2] == 2
  assert tree.get_leaf(1.2)[0] == 5 and tree.get_leaf(1.2)[2] == 3


@pytest.mark.parametrize("capacity", [4, 7, 10])
def test_sum_tree_never_returns_an_empty_leaf(capacity):
  rng, tree = np.random.default_rng(0), SumTree(capacity)
  for i in range(3):
    tree.add(rng.random(), i)
    total = tree.total_priority
    for v in [0.0, total, np.nextafter(total, 0), *(rng.random(200) * total)]:
      assert tree.get_leaf(v)[2] is not None


def test_per_probabilities_and_importance_weights():
  buf = PrioritisedReplayBuffer(4, a=0.5, b=0.4, e=0.0, seed=0)
  for i in range(4):
    buf.add((i,))
  errors = np.array([1.0, 4.0, 9.0, 16.0])
  buf.update_priorities([3, 4, 5, 6], errors)
  p = np.sqrt(errors) / np.sqrt(errors).sum()
  counts = np.zeros(4)
  for _ in range(3000):
    buf.b = 0.4
    idx, batch, w = buf.sample(8)
    drawn = np.array([x[0] for x in batch])
    np.add.at(counts, drawn, 1)
    expected = (4 * p[drawn]) ** -0.4
    assert np.allclose(w, expected / expected.max())
  assert np.allclose(counts / counts.sum(), p, atol=0.01)


def test_per_exponent_b_is_annealed_to_one():
  buf = PrioritisedReplayBuffer(4, b=0.4, b_steps=10, seed=0)
  buf.add((0,))
  for _ in range(12):
    buf.sample(2)
  assert buf.b == 1.0


# ---- the DQN update
def make_agent(cls=DQNAgent, **kw):
  seed_everything(0)
  return cls(dense_q_network((4,), 2), seed=0, **kw)


@pytest.mark.parametrize("double", [True, False])
def test_td_errors_known_answer(double):
  agent, rng = make_agent(double=double), np.random.default_rng(0)
  agent.target.set_weights([-w for w in agent.model.get_weights()])
  s, s2 = rng.normal(size=(2, 64, 4)).astype(np.float32)
  a, r = rng.integers(2, size=64), rng.random(64).astype(np.float32)
  d = (rng.random(64) < 0.3).astype(np.float32)
  q, q2, t2 = [np.array(m(x)) for m, x in
               [(agent.model, s), (agent.model, s2), (agent.target, s2)]]
  best = (q2 if double else t2).argmax(axis=1)
  assert (q2.argmax(1) != t2.argmax(1)).any()    # the two cases differ
  y = r + 0.99 * (1 - d) * t2[np.arange(64), best]
  delta = agent.gradient_step(s, a, r, s2, d, np.ones(64, np.float32))
  assert np.allclose(delta, y - q[np.arange(64), a], atol=1e-5)


def test_importance_weights_scale_the_update():
  agent = make_agent()
  before = agent.model.get_weights()
  s = np.ones((8, 4), np.float32)
  zeros = np.zeros(8, np.float32)
  agent.gradient_step(s, zeros.astype(int), zeros + 1, s, zeros, zeros)
  assert all(np.array_equal(x, y) for x, y in
             zip(before, agent.model.get_weights()))


def test_target_network_is_a_periodic_copy():
  agent = make_agent(train_start=20, train_every=1, target_every=50)
  s = np.ones(4, np.float32)
  same = lambda: all(np.array_equal(x, y) for x, y in zip(
      agent.model.get_weights(), agent.target.get_weights()))
  for i in range(49):
    agent.observe(s * i, 0, 1.0, s, False)
  assert not same()
  agent.observe(s, 0, 1.0, s, False)
  assert same()


def test_epsilon_schedule():
  agent = make_agent(eps_steps=100, eps_min=0.1)
  assert agent.epsilon == 1.0
  agent.steps = 50
  assert agent.epsilon == pytest.approx(0.55)
  agent.steps = 1000
  assert agent.epsilon == pytest.approx(0.1)


@pytest.mark.parametrize("cls", [DQNAgent, DQNPERAgent])
def test_converges_to_the_exact_values_of_a_chain(cls):
  """Five states in a row; 'right' moves on, 'left' goes back, -1 per
  step, +10 for reaching the end. Compared with value iteration."""
  n, g = 5, 0.9
  def step(s, a):
    s2 = min(s + 1, n) if a else max(s - 1, 0)
    return s2, (10.0 if s2 == n else -1.0), s2 == n
  Q = np.zeros((n, 2))
  for _ in range(300):
    for s in range(n):
      for a in range(2):
        s2, r, d = step(s, a)
        Q[s, a] = r + (0 if d else g * Q[s2].max())
  seed_everything(0)
  agent = cls(dense_q_network((n + 1,), 2, (32,)), gamma=g, lr=3e-3,
              train_start=200, train_every=1, target_every=50, seed=0)
  states, rng = np.eye(n + 1, dtype=np.float32), np.random.default_rng(0)
  for _ in range(5000):
    s, a = int(rng.integers(n)), int(rng.integers(2))
    s2, r, d = step(s, a)
    agent.observe(states[s], a, r, states[s2], d)
  assert np.abs(np.array(agent.model(states[:n])) - Q).max() < 0.5


def test_training_is_reproducible():
  runs = []
  for _ in range(2):
    agent = make_agent(train_start=100)
    runs.append((train(gym.make("CartPole-v1"), agent, 1500, seed=3),
                 agent.model.get_weights()))
  assert runs[0][0] == runs[1][0]
  assert all(np.array_equal(x, y) for x, y in zip(runs[0][1], runs[1][1]))


def test_time_limit_ends_the_episode_but_is_not_terminal():
  env = gym.make("CartPole-v1", max_episode_steps=5)
  agent = make_agent(train_start=10**9)
  end_steps, returns = train(env, agent, 100)
  assert max(returns) <= 5 and end_steps[-1] <= 100
  assert sum(e[4] for e in agent.memory.buffer[:100]) == 0


@pytest.mark.slow
def test_cartpole_values_stay_bounded_and_push_the_right_way():
  """Regression: with a Huber loss the Q values grew far beyond the
  largest possible return of 100, and the agent pushed the wrong way."""
  agent = make_agent(eps_steps=40_000)
  train(gym.make("CartPole-v1"), agent, 16_000, seed=0)
  states = np.stack([x[0] for x in agent.memory.sample(500)])
  assert np.array(agent.model(states)).max() < 110
  assert agent.greedy(np.array([0, 0, 0.1, 0.5], np.float32)) == 1
  assert agent.greedy(np.array([0, 0, -0.1, -0.5], np.float32)) == 0


# ---- environments
def test_energy_scale():
  assert energy((-np.pi / 6, 0.0)) == pytest.approx(0.0)
  assert energy((0.5, 0.0)) == pytest.approx(1.0)


def test_shaping_only_adds_a_telescoping_sum():
  g, env = 0.99, EnergyShaping(gym.make("MountainCar-v0"), 0.99, 30.0)
  state, _ = env.reset(seed=0)
  start, extra, rng = env.potential(state), 0.0, np.random.default_rng(0)
  for t in range(50):
    state, r, term, trunc, info = env.step(int(rng.integers(3)))
    assert info["original_reward"] == -1.0
    extra += g**t * (r - info["original_reward"])
  assert extra == pytest.approx(g**50 * env.potential(state) - start)


def test_evaluate_uses_seeded_episodes():
  env = gym.make("CartPole-v1")
  a, b = [evaluate(env, lambda s: int(s[2] > 0), 5, 7) for _ in range(2)]
  assert a == b and len(a["returns"]) == 5


def test_atari_wrapper():
  pytest.importorskip("ale_py")
  from atari_dqn import conv_q_network, dueling_q_network
  from wrappers import make_atari
  env = make_atari()
  first, _ = env.reset(seed=0)
  assert first.shape == (84, 84, 4) and first.dtype == np.uint8
  second, r, *_ , info = env.step(0)
  assert np.array_equal(second[..., :3], first[..., 1:])   # stack shifts
  assert r in (-1.0, 0.0, 1.0) and "original_reward" in info
  for build in (conv_q_network, dueling_q_network):
    assert build(env.action_space.n)(first[None]).shape == (1, 9)


def test_dueling_network_mean_advantage_is_removed():
  from atari_dqn import dueling_q_network
  net = dueling_q_network(3)
  x = np.random.default_rng(0).integers(0, 255, (2, 84, 84, 4))
  value_layer = [l for l in net.layers if getattr(l, "units", None) == 1][0]
  import keras
  v = keras.Model(net.inputs[0], value_layer.output)(x)
  assert np.allclose(np.mean(net(x), axis=1), np.array(v)[:, 0], atol=1e-4)


def test_runs_with_another_number_of_steps_are_refused(tmp_path):
  import run_experiments
  path = tmp_path / "run.json"
  assert not run_experiments.is_done(path, 100)
  path.write_text('{"steps": 100}')
  assert run_experiments.is_done(path, 100)
  with pytest.raises(SystemExit):
    run_experiments.is_done(path, 200)
