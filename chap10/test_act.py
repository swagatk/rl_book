"""Tests for the Chapter 10 code: python -m pytest chap10"""
import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym
import numpy as np
import pytest
import tensorflow as tf

from act import ACT, ACTAgent, Attention, Runner, positions
from experts import (LanderExpert, MemorylessExpert, PickExpert, collect,
                     evaluate, make_env, run_episode)
from sac_utils import seed_everything

TINY = dict(d=8, n_heads=2, n_layers=1, n_z=2)


def random_demos(n=3, length=12, seed=0):
  rng = np.random.default_rng(seed)
  return [(rng.normal(size=(length, 3)), rng.uniform(-1, 1, (length, 2)))
          for _ in range(n)]


# ---- the transformer
def test_attention_by_hand():
  layer = Attention(2, 1)
  layer(tf.zeros((1, 1, 2)), tf.zeros((1, 3, 2)))
  for dense in (layer.q, layer.k, layer.v, layer.out):
    dense.set_weights([np.eye(2), np.zeros(2)])
  x, memory = np.float32([[[1, 0]]]), np.float32([[[2, 0], [0, 1], [5, 5]]])
  w = np.exp(np.array([2, 0, 5]) / np.sqrt(2))
  assert np.allclose(layer(x, memory)[0, 0], w @ memory[0] / w.sum())
  w[2] = 0                     # the last row is not valid
  valid = np.float32([[1, 1, 0]])
  assert np.allclose(layer(x, memory, valid)[0, 0], w @ memory[0] / w.sum())


def test_heads_work_separately():
  layer = Attention(4, 2)
  layer(tf.zeros((1, 1, 4)), tf.zeros((1, 2, 4)))
  for dense in (layer.q, layer.k, layer.v, layer.out):
    dense.set_weights([np.eye(4), np.zeros(4)])
  x = np.float32([[[1, 0, 0, 1]]])
  memory = np.float32([[[3, 0, 0, 0], [0, 0, 0, 3]]])
  p = np.exp(3 / np.sqrt(2)) / (np.exp(3 / np.sqrt(2)) + 1)
  assert np.allclose(layer(x, memory)[0, 0], [3 * p, 0, 0, 3 * p])


def test_positions():
  x = positions(5, 4)
  assert x.shape == (5, 4) and np.allclose(x[0], [0, 1, 0, 1])
  assert np.allclose(x[3], [np.sin(3), np.cos(3), np.sin(.03), np.cos(.03)])


@pytest.mark.parametrize("cvae", [True, False])
def test_shapes_and_unused_parts(cvae):
  net = ACT(3, 2, chunk=5, cvae=cvae, **TINY)
  state = tf.random.normal((4, 3))
  out = net.decode(state, tf.random.normal((4, 2)))
  assert out.shape == (4, 5, 2)
  # the queries differ, so the actions of a chunk do too
  assert not np.allclose(out[:, 0], out[:, 1])
  other = net.decode(state, tf.random.normal((4, 2)))
  assert np.allclose(out, other) == (not cvae)   # z only matters with CVAE


def test_encoder_ignores_steps_after_the_end():
  net = ACT(3, 2, chunk=5, **TINY)
  state, a = tf.zeros((1, 3)), np.random.normal(size=(1, 5, 2)).astype("f")
  valid = np.float32([[1, 1, 1, 0, 0]])
  b, c = a.copy(), a.copy()
  b[:, 3:] += 1.0
  c[:, 2] += 1.0
  mean = [net.encode(state, x, valid)[0].numpy() for x in (a, b, c)]
  assert np.allclose(mean[0], mean[1], atol=1e-6)
  assert not np.allclose(mean[0], mean[2])


# ---- data and training
def test_chunks_at_the_end_of_an_episode():
  agent = ACTAgent(3, 2, chunk=5, **TINY)
  demos = random_demos()
  agent.set_data(demos)
  states, chunks, valid = agent.data
  assert states.shape == (36, 3) and chunks.shape == (36, 5, 2)
  s_mean, s_std, a_mean, a_std = agent.scale
  raw = chunks * a_std + a_mean
  s, a = demos[1]              # the second episode: rows 12 to 23
  assert np.allclose(states[12:24] * s_std + s_mean, s, atol=1e-5)
  assert np.allclose(raw[12], a[:5], atol=1e-5) and valid[12].all()
  assert np.allclose(raw[21, :3], a[9:], atol=1e-5)
  assert valid[21].tolist() == [1, 1, 1, 0, 0]
  assert valid[23].tolist() == [1, 0, 0, 0, 0]
  assert np.allclose(raw[23], a[11], atol=1e-5)     # never the next episode


def test_loss_by_hand():
  """With an encoder and a decoder that return known values."""
  agent = ACTAgent(3, 2, chunk=2, beta=0.5, **TINY)
  mean, log_var = np.float32([[1, 0]]), np.float32([[0, np.log(4)]])
  agent.net.encode = lambda *a: (mean, log_var)
  seen = []

  def decode(state, z):
    seen.append(z)
    return tf.zeros((1, 2, 2)) * sum(
        tf.reduce_sum(w) for w in agent.net.trainable_variables)
  agent.net.decode = decode
  agent.net.queries  # built
  agent.optimizer.apply_gradients = lambda pairs: None
  tf.config.run_functions_eagerly(True)
  try:
    l1, kl = agent.update(np.zeros((1, 3), "f"),
                          np.float32([[[1, -3], [100, 100]]]),
                          np.float32([[1, 0]]), np.float32([[1, 1]]))
  finally:
    tf.config.run_functions_eagerly(False)
  assert float(l1) == pytest.approx(2.0)         # the last step is ignored
  assert float(kl) == pytest.approx(0.5 * (1 + 4 - np.log(4) - 1))
  assert np.allclose(seen[0], [[2, 2]])          # mean + std * eps


def test_predict_normalises_the_state_and_uses_z_0():
  agent = ACTAgent(3, 2, chunk=5, **TINY)
  demos = [(s * [1, 5, 20] + 50, a) for s, a in random_demos()]
  agent.set_data(demos)
  s_mean, s_std, a_mean, a_std = agent.scale
  assert np.allclose(s_std / s_std[0], [1, 5, 20], rtol=0.5)
  s = demos[0][0][4]
  x = agent.net.decode(np.float32((s - s_mean) / s_std)[None], tf.zeros((1, 2)))
  expected = np.clip(x[0] * a_std + a_mean, -1, 1)
  assert np.allclose(agent.predict(s), expected, atol=1e-5)
  assert np.allclose(agent.predict(s, np.zeros((1, 2), "f")), expected,
                     atol=1e-5)
  assert not np.allclose(agent.predict(s, np.ones((1, 2), "f")), expected,
                         atol=1e-3)


@pytest.mark.slow
def test_beta_limits_what_z_contains():
  kl = []
  for beta in (0.001, 10.0):
    seed_everything(0)
    agent = ACTAgent(3, 2, chunk=4, lr=3e-3, beta=beta, **TINY)
    agent.set_data(random_demos())
    kl.append(agent.fit(400)[-20:, 1].mean())
  assert kl[1] < 0.05 < 0.5 < kl[0]


@pytest.mark.slow
@pytest.mark.parametrize("cvae", [True, False])
def test_overfits_a_few_demonstrations(cvae):
  seed_everything(0)
  agent = ACTAgent(3, 2, chunk=4, cvae=cvae, lr=3e-3, beta=1e-3, d=32,
                   n_heads=2, n_layers=1, n_z=4)
  demos = random_demos(2, 10)
  agent.set_data(demos)
  losses = agent.fit(800)
  assert losses[-20:, 0].mean() < 0.15 < 0.7 < losses[:5, 0].mean()
  if not cvae:                 # predictions are in the units of the actions
    assert np.all(losses[:, 1] == 0)
    s, a = demos[0]
    assert np.abs(agent.predict(s[2]) - a[2:6]).mean() < 0.15


# ---- execution
class Counting:
  """Predicts 100 t + i at time t for the action i steps ahead."""
  chunk = 3

  def predict(self, state):
    return np.array([[100.0 * state[0] + i] for i in range(self.chunk)])


def actions(runner, n=6):
  return [float(runner.act(np.array([t]))[0]) for t in range(n)]


def test_whole_chunks_and_replanning():
  assert actions(Runner(Counting())) == [0, 1, 2, 300, 301, 302]
  assert actions(Runner(Counting(), 2)) == [0, 1, 200, 201, 400, 401]
  assert actions(Runner(Counting(), 1)) == [0, 100, 200, 300, 400, 500]


def test_ensemble_weights_the_oldest_prediction_most():
  runner = Runner(Counting(), ensemble=True, m=0.5)
  w = np.exp([0.0, -0.5, -1.0])
  expected = [0, np.dot(w[:2], [1, 100]) / w[:2].sum(),
              np.dot(w, [2, 101, 200]) / w.sum(),
              np.dot(w, [102, 201, 300]) / w.sum()]
  assert np.allclose(actions(runner, 4), expected)
  runner.reset()               # nothing is left of the last episode
  assert actions(runner, 1) == [0]


# ---- experts and environments
def test_lander_expert_is_the_one_of_gymnasium():
  from gymnasium.envs.box2d.lunar_lander import heuristic
  env = make_env("LunarLander-v3")
  rng = np.random.default_rng(0)
  for _ in range(200):
    s = rng.normal(size=8) * 0.5
    s[6:] = rng.integers(0, 2, 2)
    assert np.allclose(LanderExpert().act(s), heuristic(env.unwrapped, s))


@pytest.mark.parametrize("pauses", [False, True])
def test_pick_expert_solves_the_task(pauses):
  env, expert = make_env("FetchPickAndPlace-v4"), PickExpert(pauses)
  rng, still = np.random.default_rng(0), []
  for i in range(10):
    expert.reset(rng)
    states, a, _, solved = run_episode(env, expert.act, i)
    assert solved == 1.0 and len(a) == 100 and states.shape[1] == 28
    # steps without a movement while the gripper is still open
    still.append(int(((np.abs(a[:, :3]).sum(1) == 0) & (a[:, 3] > 0)).sum()))
    if not pauses:             # it closes the gripper for 8 steps
      closing = (np.abs(a[:, :3]).sum(1) == 0) & (a[:, 3] < 0)
      assert closing.sum() == 8
      assert np.all(np.abs(a) <= 1)
  assert (min(still) >= 3 and len(set(still)) > 3) if pauses else max(
      still) == 0


def test_memoryless_expert():
  env, expert = make_env("FetchPickAndPlace-v4"), MemorylessExpert()
  for i in range(10):
    states, a, _, solved = run_episode(env, expert.act, i)
    assert solved == 1.0
    # the same state always gives the same action, in any order
    j = np.random.default_rng(i).permutation(100)
    assert np.allclose([expert.act(states[k]) for k in j], a[j], atol=1e-4)


def test_state_contains_what_the_expert_needs():
  env = make_env("FetchPickAndPlace-v4")
  s, _ = env.reset(seed=3)
  raw = env.unwrapped._get_obs()
  assert np.allclose(s[:25], raw["observation"])
  assert np.allclose(s[3:6], raw["achieved_goal"])
  assert np.allclose(s[-3:], raw["desired_goal"])


class Lamp(gym.Env):
  """Solved from step 4 on; every second episode cannot be solved."""
  observation_space = gym.spaces.Box(-1, 99, (1,), np.float32)
  action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

  def reset(self, seed=None, options=None):
    self.t, self.good = 0, seed % 2 == 1
    return np.zeros(1), {}

  def step(self, action):
    self.t += 1
    ok = float(self.good and self.t >= 4)
    return np.full(1, self.t), ok - 1.0, False, self.t == 20, {
        "is_success": ok}


class Same:
  def reset(self, rng=None):
    self.t = 0

  def act(self, s):
    self.t += 1
    return np.array([0.1 * (self.t % 2)])


def test_collect_keeps_solved_episodes_and_trims_them():
  demos = collect(Lamp(), Same(), 3, seed=0, hold=2)
  assert len(demos) == 3
  for s, a in demos:           # solved after steps 4, 5 and 6
    assert s[:, 0].tolist() == [0, 1, 2, 3, 4, 5] and a.shape == (6, 1)


def test_evaluate():
  result = evaluate(Lamp(), Same(), n_episodes=4, seed=0)
  assert result["success_rate"] == 0.5
  assert result["mean_return"] == pytest.approx((-20 - 3) / 2)
  assert result["change"] == pytest.approx(0.1)


# ---- experiments
def test_saved_runs_with_other_settings_are_refused(tmp_path):
  import run_experiments as run
  path = tmp_path / "run.json"
  plan = run.planned("lander", "ACT", 5, {})
  assert not run.is_done(path, plan)
  path.write_text(json.dumps(dict(plan=plan)))
  assert run.is_done(path, plan)
  with pytest.raises(SystemExit):
    run.is_done(path, run.planned("lander", "ACT", 5, {"cvae": False}))


def test_longer_training_is_part_of_the_plan():
  import run_experiments as run
  assert run.planned("hesitant", "ACT", 20, {})["n_updates"] == 5000
  assert run.planned("hesitant", "ACT, long", 20, {})["n_updates"] == 20_000


def test_training_and_evaluation_episodes_differ():
  """Demonstrations use the seeds 1000 s + i, evaluation 100,000 and up."""
  from settings import N_DEMOS, SEEDS
  first = inspect.signature(evaluate).parameters["seed"].default
  assert 1000 * SEEDS + 10 * N_DEMOS < first


def test_outcomes_of_an_episode():
  from failures import outcome
  s = np.zeros((40, 28))
  s[:, 3:6] = [1.0, 1.0, 0.4]
  s[:, :3] = s[:, 3:6]
  s[:, 9:11] = 0.025
  assert outcome(s, 1.0) == "solved"
  assert outcome(s, 0.0) == "holds the cube, not at the goal"
  wide = s.copy()
  wide[:, 9:11] = 0.05
  above = wide.copy()
  above[:, 2] += 0.08
  assert outcome(above, 0.0) == "waits above the cube"
  above[:, 0] += 0.1
  assert outcome(above, 0.0) == "other"
  wide[10:, 3] += 0.1
  assert outcome(wide, 0.0) == "lost the cube"


def test_one_run_uses_its_settings_and_its_seed(tmp_path, monkeypatch):
  """Records what a run passes on, without any training."""
  import act
  import experts
  import run_experiments as run
  calls = {"runners": []}

  class Agent:
    def __init__(self, n_states, n_actions, chunk, seed=0, **options):
      calls["agent"] = (n_states, n_actions, chunk, seed, options)

    def set_data(self, demos):
      calls["demos"] = demos

    def fit(self, n_updates):
      calls["updates"] = n_updates
      return np.zeros((100, 2))

  def fake_collect(env, expert, n_demos, seed=0):
    calls["collect"] = (type(expert).__name__, n_demos, seed)
    return [(np.zeros((2, 8)), np.zeros((2, 2)))]

  def fake_runner(agent, n_execute=None, ensemble=False):
    return n_execute, ensemble
  monkeypatch.setattr(act, "ACTAgent", Agent)
  monkeypatch.setattr(act, "Runner", fake_runner)
  monkeypatch.setattr(experts, "collect", fake_collect)
  monkeypatch.setattr(experts, "evaluate", lambda env, r: dict(
      success_rate=0.0, runner=r))
  for name in ["set_intra_op_parallelism_threads",
               "set_inter_op_parallelism_threads"]:
    monkeypatch.setattr(tf.config.threading, name, lambda n: None)
  out = tmp_path / "x.json"
  run.one_run(("lander", "ACT, long", 5, {"beta": 2.0}, 3, out))
  assert calls["agent"] == (8, 2, 5, 3, {"beta": 2.0})
  assert calls["collect"] == ("LanderExpert", 50, 3)
  assert calls["updates"] == 20_000
  results = json.loads(out.read_text())["results"]
  assert {k: v["runner"] for k, v in results.items()} == {
      "whole chunk": [None, False], "first action": [1, False],
      "ensemble": [None, True]}


@pytest.mark.slow
def test_one_run(tmp_path, monkeypatch):
  import run_experiments as run
  import settings
  monkeypatch.setattr(settings, "N_DEMOS", 3)
  monkeypatch.setattr(settings, "N_UPDATES", 60)
  for name in ["set_intra_op_parallelism_threads",
               "set_inter_op_parallelism_threads"]:
    monkeypatch.setattr(tf.config.threading, name, lambda n: None)
  import experts
  monkeypatch.setattr(experts, "evaluate", lambda env, r, f=experts.evaluate:
                      f(env, r, n_episodes=2))
  out = tmp_path / "x.json"
  run.one_run(("hesitant", "ACT, beta 1", 20, {"beta": 1.0}, 0, out))
  r = json.loads(out.read_text())
  assert set(r["results"]) == {"whole chunk", "first action", "ensemble"}
  assert r["plan"]["options"] == {"beta": 1.0} and len(r["losses"]) == 50
  assert np.shape(r["probe"]["random"]) == (20, 20)
