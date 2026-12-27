"""Tests for the Chapter 11 code: python -m pytest chap11/test_diffusion.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pytest
import tensorflow as tf

from diffusion import (Denoiser, DiffusionAgent, RecedingRunner,
                       cosine_schedule)
from experts import collect, run_episode
from obstacle import RADIUS, Obstacle, ObstacleExpert
from sac_utils import seed_everything

TINY = dict(d=8, n_heads=2, n_layers=1)


def random_demos(n=3, length=12, seed=0):
  rng = np.random.default_rng(seed)
  return [(rng.normal(size=(length, 3)), rng.uniform(-1, 1, (length, 2)))
          for _ in range(n)]


# ---- the schedule and the samplers
def test_schedule():
  a = cosine_schedule(50)
  assert a.shape == (51,) and a[0] == 1.0 and 0 < a[-1] < 0.001
  assert np.all(np.diff(a) < 0)
  beta = 1 - a[1:] / a[:-1]
  assert beta.max() <= 0.9991 and 0 < beta.min()
  # the formula of Nichol and Dhariwal, at one step
  f = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2)**2
  assert a[10] == pytest.approx(f(0.2) / f(0), rel=1e-4)


class Linear:
  """A 'network' whose noise prediction is known; small, so that the
  estimate of the clean chunk stays between -1 and 1."""
  def __call__(self, x, k, states):
    return 0.9 * x + 0.05


def test_ddpm_is_the_update_of_appendix_b():
  agent = DiffusionAgent(3, 2, chunk=4, n_steps=8, **TINY)
  agent.net = Linear()
  a = np.float64(agent.alpha_bar)
  rng = np.random.default_rng(0)
  noise = np.float32(0.05 * rng.normal(size=(9, 1, 4, 2)))
  x = np.float64(noise[0])
  for i, k in enumerate(range(8, 0, -1)):
    alpha, beta = a[k] / a[k - 1], 1 - a[k] / a[k - 1]
    eps = 0.9 * x + 0.05
    clean = (x - np.sqrt(1 - a[k]) * eps) / np.sqrt(a[k])
    clean = np.clip(clean, -1, 1)
    eps = (x - np.sqrt(a[k]) * clean) / np.sqrt(1 - a[k])
    mean = (x - beta / np.sqrt(1 - a[k]) * eps) / np.sqrt(alpha)
    std = np.sqrt((1 - a[k - 1]) / (1 - a[k]) * beta)
    x = mean + std * noise[i + 1]
  assert np.allclose(agent.denoise(np.zeros((1, 1, 3), "f"), noise), x,
                     atol=1e-4)


def test_ddim_with_the_exact_noise_finds_the_clean_chunk():
  """If the network knows the clean chunk, any number of steps finds it."""
  agent = DiffusionAgent(3, 2, chunk=4, n_steps=50, **TINY)
  target = np.float32(np.random.default_rng(0).uniform(-1, 1, (1, 4, 2)))

  def exact(x, k, states):
    a = tf.gather(agent.alpha_bar, k)[:, None, None]
    return (x - tf.sqrt(a) * target) / tf.sqrt(1 - a)
  agent.net = exact
  rng = np.random.default_rng(1)
  for n, eta in [(None, 1.0), (10, 0.0), (2, 0.0), (1, 0.0)]:
    agent.set_sampler(n, eta)
    assert len(agent.path) == (n or 50) + 1
    assert agent.path[0] == 50 and agent.path[-1] == 0
    noise = np.float32(rng.normal(size=(len(agent.path), 1, 4, 2)))
    x = agent.sample(np.zeros((1, 1, 3), "f"), noise)
    assert np.allclose(x, target, atol=1e-3)


def smooth_denoiser(agent):
  """A fixed function in place of the network. Its clean chunks stay well
  inside [-1, 1] and depend on the noisy ones. With random weights
  (6 of 1000 trials), all actions can end at the limits, where a change of
  the noise is lost."""
  def net(x, k, states):
    a = tf.gather(agent.alpha_bar, k)[:, None, None]
    return (x - tf.sqrt(a) * 0.8 * tf.tanh(x)) / tf.sqrt(1 - a)
  return net


def test_ddim_uses_only_the_first_noise():
  agent = DiffusionAgent(3, 2, chunk=4, n_steps=10, **TINY)
  agent.net = smooth_denoiser(agent)
  noise = np.float32(np.random.default_rng(0).normal(size=(6, 1, 4, 2)))
  other = noise.copy()
  other[1:] += 1.0
  s = np.zeros((1, 1, 3), "f")
  agent.set_sampler(5, 0.0)
  assert np.allclose(agent.sample(s, noise), agent.sample(s, other))
  agent.set_sampler(5, 1.0)
  assert not np.allclose(agent.sample(s, noise), agent.sample(s, other))


def test_the_last_step_adds_no_noise():
  agent = DiffusionAgent(3, 2, chunk=4, n_steps=5, **TINY)
  agent.net = smooth_denoiser(agent)
  noise = np.float32(np.random.default_rng(0).normal(size=(6, 1, 4, 2)))
  other = noise.copy()
  other[-1] += 1.0
  s = np.zeros((1, 1, 3), "f")
  x = agent.sample(s, noise)
  assert np.allclose(x, agent.sample(s, other))
  assert np.abs(x).max() <= 1.0 + 1e-5
  other[-2] += 1.0              # the step before does add noise
  assert not np.allclose(x, agent.sample(s, other))


def test_samples_of_the_exact_denoiser_for_two_modes():
  """All chunks are +0.7 or -0.7, so the best prediction is known. DDPM
  has to return one of the two, each about half of the time."""
  agent = DiffusionAgent(1, 1, chunk=4, n_steps=50, **TINY)

  def best(x, k, states):
    a = tf.gather(agent.alpha_bar, k)[:, None, None]
    total = tf.reduce_sum(x, axis=1, keepdims=True)
    clean = 0.7 * tf.tanh(0.7 * tf.sqrt(a) * total / (1 - a))
    return (x - tf.sqrt(a) * clean) / tf.sqrt(1 - a)
  agent.net = best
  noise = np.float32(np.random.default_rng(0).normal(size=(51, 400, 4, 1)))
  x = agent.sample(np.zeros((400, 1, 1), "f"), noise).numpy()
  assert np.allclose(np.abs(x), 0.7, atol=0.02)
  assert np.all(np.abs(np.sign(x).sum(axis=1)) == 4)
  assert 0.42 < np.mean(x > 0) < 0.58


# ---- the network
def test_network_uses_all_its_inputs():
  net = Denoiser(3, 2, chunk=5, n_obs=2, **TINY)
  rng = np.random.default_rng(0)
  x = np.float32(rng.normal(size=(4, 5, 2)))
  s = np.float32(rng.normal(size=(4, 2, 3)))
  k = np.int32([1, 2, 3, 4])
  out = net(x, k, s)
  assert out.shape == (4, 5, 2)
  assert not np.allclose(out, net(x + 0.5, k, s), atol=1e-4)
  assert not np.allclose(out, net(x, k + 10, s), atol=1e-4)
  assert not np.allclose(out, net(x, k, s[:, ::-1]), atol=1e-4)


# ---- data and training
def test_chunks_and_histories():
  agent = DiffusionAgent(3, 2, chunk=5, n_obs=3, **TINY)
  demos = random_demos()
  agent.set_data(demos)
  states, chunks = agent.data
  assert states.shape == (36, 3, 3) and chunks.shape == (36, 5, 2)
  raw = states * agent.scale[1] + agent.scale[0]
  s, a = demos[1]              # the second episode: rows 12 to 23
  assert np.allclose(raw[12], s[[0, 0, 0]], atol=1e-5)
  assert np.allclose(raw[13], s[[0, 0, 1]], atol=1e-5)
  assert np.allclose(raw[17], s[3:6], atol=1e-5)
  assert np.allclose(chunks[12], a[:5], atol=1e-6)
  assert np.allclose(chunks[21], a[[9, 10, 11, 11, 11]], atol=1e-6)


def test_loss_by_hand():
  agent = DiffusionAgent(3, 2, chunk=2, n_steps=10, **TINY)
  seen = []

  class Net:
    trainable_variables = []

    def __call__(self, x, k, states):
      seen.append(np.array(x))
      return tf.zeros_like(x)

  class Optimizer:
    def apply_gradients(self, pairs):
      pass
  agent.net, agent.optimizer = Net(), Optimizer()
  a = np.ones((2, 2, 2), "f")
  noise = np.float32([[[1, 2], [3, 4]], [[0, 0], [0, 2]]])
  loss = agent.update(np.zeros((2, 1, 3), "f"), a, np.int32([1, 10]), noise)
  assert float(loss) == pytest.approx((1 + 4 + 9 + 16 + 4) / 8)
  for i, k in enumerate([1, 10]):
    ab = agent.alpha_bar[k]
    assert np.allclose(seen[0][i], np.sqrt(ab) + np.sqrt(1 - ab) * noise[i])


def test_fit_draws_every_step_from_1_to_K_and_averages_the_weights():
  agent = DiffusionAgent(3, 2, chunk=2, n_steps=4, batch=16, **TINY)
  agent.set_data(random_demos())
  ks = set()
  real = agent.update

  def update(states, actions, k, noise):
    ks.update(np.array(k).tolist())
    return real(states, actions, k, noise)
  agent.update = update
  before = [w.numpy() for w in agent.net.trainable_variables]
  tf.config.run_functions_eagerly(True)
  try:
    agent.fit(20)
  finally:
    tf.config.run_functions_eagerly(False)
  assert ks == {1, 2, 3, 4}
  after = [w.numpy() for w in agent.net.trainable_variables]
  average = agent.optimizer._model_variables_moving_average
  assert all(np.allclose(x, y) for x, y in zip(after, average))
  assert not np.allclose(before[0], after[0])


@pytest.mark.slow
def test_learns_two_modes():
  """One state, two chunks: samples are close to one of the two, and both
  occur. The average, zero, does not."""
  seed_everything(0)
  agent = DiffusionAgent(1, 1, chunk=4, n_steps=20, batch=64, d=32,
                         n_heads=2, n_layers=1)
  agent.set_data([(np.zeros((1, 1)), np.full((1, 1), sign * 0.7))
                  for sign in (-1, 1)])
  agent.fit(3000)
  for n, eta in [(None, 1.0), (10, 0.0)]:
    agent.set_sampler(n, eta)
    x = agent.predict(np.zeros((1, 1)), n=200)
    mean = x.mean(axis=(1, 2))
    assert np.mean(np.abs(np.abs(x) - 0.7) < 0.15) > 0.95
    assert 0.3 < np.mean(mean > 0) < 0.7


# ---- execution
class Counting:
  """Predicts 100 t + i at time t, and remembers the states it got."""
  chunk, n_obs = 4, 2

  def __init__(self):
    self.seen = []

  def predict(self, states):
    self.seen.append(states[:, 0].tolist())
    return np.array([[[100.0 * states[-1, 0] + i] for i in range(4)]])


def test_receding_horizon():
  agent = Counting()
  runner = RecedingRunner(agent, 3)
  for _ in range(2):           # reset forgets the last episode
    runner.reset()
    agent.seen.clear()
    a = [float(runner.act(np.array([t]))[0]) for t in range(7)]
    assert a == [0, 1, 2, 300, 301, 302, 600]
    assert agent.seen == [[0, 0], [2, 3], [5, 6]]
  assert RecedingRunner(agent).n_execute == 4


# ---- the obstacle task
def test_obstacle():
  env = Obstacle()
  s, _ = env.reset(seed=0)
  assert s[1] == -1 and abs(s[0]) <= 0.2 and abs(s[2]) <= 0.2
  s2, r, terminated, truncated, info = env.step(np.array([0.5, 9.0]))
  assert np.allclose(s2 - s, [0.05, 0.1, 0])   # limited to one step
  assert not terminated and r == 0
  while not terminated:        # straight ahead: a crash
    s, r, terminated, truncated, info = env.step(np.array([0.0, 1.0]))
  assert np.linalg.norm(s[:2]) < RADIUS and info["is_success"] == 0


def test_obstacle_expert_uses_both_sides():
  demos = collect(Obstacle(), ObstacleExpert(), 60)
  sides = [np.sign(s[np.abs(s[:, 1]).argmin(), 0]) for s, _ in demos]
  assert 15 < sides.count(1.0) < 45
  assert all(np.abs(a).max() <= 1 for _, a in demos)
  env, expert, rng = Obstacle(), ObstacleExpert(), np.random.default_rng(1)
  for i in range(50):
    expert.reset(rng)
    assert run_episode(env, expert.act, i)[3] == 1.0


# ---- the other policies and the experiments
def test_squared_error_by_hand():
  from baselines import SquaredErrorAgent
  agent = SquaredErrorAgent(3, 2, chunk=2, **TINY)
  agent.net.decode = lambda state, z: tf.zeros((1, 2, 2)) * sum(
      tf.reduce_sum(w) for w in agent.net.trainable_variables)
  agent.optimizer.apply_gradients = lambda pairs: None
  tf.config.run_functions_eagerly(True)
  try:
    loss, kl = agent.update(np.zeros((1, 3), "f"),
                            np.float32([[[1, -3], [100, 100]]]),
                            np.float32([[1, 0]]), None)
  finally:
    tf.config.run_functions_eagerly(False)
  assert float(loss) == pytest.approx(5.0) and kl == 0.0


def test_random_z_changes_the_plan():
  from act import ACTAgent
  from baselines import RandomZ, act_runners
  agent = ACTAgent(3, 2, chunk=4, n_z=2, **TINY)
  agent.set_data(random_demos())
  policy, s = RandomZ(agent), np.zeros(3)
  assert not np.allclose(policy.predict(s), policy.predict(s), atol=1e-4)
  runners = act_runners(agent)
  assert {k: r.n_execute for k, r in runners.items()} == {
      "whole chunk": 4, "half chunk": 2, "first action": 1, "ensemble": 1,
      "random z": 4}
  assert runners["ensemble"].ensemble


def test_share_left():
  import run_experiments as run

  class Side:
    def __init__(self, sides):
      self.sides, self.i = sides, -1
      self.expert = ObstacleExpert()

    def reset(self):
      self.i += 1
      self.expert.reset(np.random.default_rng(0))
      self.expert.corner = np.array([0.6 * self.sides[self.i], 0.0])

    def act(self, s):
      return self.expert.act(s)
  # the third one goes straight ahead and crashes: not counted
  assert run.share_left(Obstacle(), Side([-1, 1, 0, -1]), 4) == 2 / 3


def test_samplers_of_the_evaluation(monkeypatch):
  import experts
  import run_experiments as run
  seen = []

  class Agent:
    chunk, n_obs, n_steps = 20, 1, 50

    def set_sampler(self, n=None, eta=1.0):
      self.now = (n, eta)
  agent = Agent()
  monkeypatch.setattr(experts, "evaluate", lambda env, r: seen.append(
      (*agent.now, r.n_execute)))
  names = list(run.evaluate_diffusion(None, agent))
  assert dict(zip(names, seen)) == {
      "whole chunk": (None, 1.0, 20), "half chunk": (None, 1.0, 10),
      "first action": (None, 1.0, 1), "DDIM 10": (10, 0.0, 10),
      "DDIM 5": (5, 0.0, 10), "DDIM 2": (2, 0.0, 10)}
  assert agent.now == (None, 1.0)


def test_plans_and_saved_runs(tmp_path):
  import json
  import run_experiments as run
  from settings import QUICK, RUNS
  assert set(QUICK) <= set(RUNS) and len(set(RUNS)) == len(RUNS) == 14
  plan = run.planned("hesitant", "Diffusion, 2 states")
  assert plan["options"] == {"n_obs": 2} and plan["n_updates"] == 20_000
  path = tmp_path / "run.json"
  assert not run.is_done(path, plan)
  path.write_text(json.dumps(dict(plan=plan)))
  assert run.is_done(path, plan)
  with pytest.raises(SystemExit):
    run.is_done(path, run.planned("hesitant", "Diffusion"))


def test_same_demonstrations_and_episodes_as_chapter_10():
  import importlib.util
  import settings
  path = os.path.join(HERE, "..", "chap10", "settings.py")
  spec = importlib.util.spec_from_file_location("chap10_settings", path)
  old = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(old)
  assert settings.N_DEMOS == old.N_DEMOS and settings.SEEDS == old.SEEDS
  for task in ("scripted", "hesitant", "lander"):
    assert settings.TASKS[task] == old.TASKS[task][:3]


@pytest.mark.slow
@pytest.mark.parametrize("task,policy", [
    ("obstacle", "Diffusion"), ("obstacle", "ACT"),
    ("hesitant", "Diffusion, 2 states"), ("obstacle", "squared error"),
    ("lander", "Diffusion, k=1")])
def test_one_run(task, policy, tmp_path, monkeypatch):
  import json
  import experts
  import run_experiments as run
  import settings
  monkeypatch.setattr(settings, "N_DEMOS", 3)
  monkeypatch.setattr(settings, "N_UPDATES", 60)
  monkeypatch.setattr(settings, "BATCH", 8)
  for name in ["set_intra_op_parallelism_threads",
               "set_inter_op_parallelism_threads"]:
    monkeypatch.setattr(tf.config.threading, name, lambda n: None)
  monkeypatch.setattr(experts, "evaluate", lambda env, r, f=experts.evaluate:
                      f(env, r, n_episodes=1))
  out = tmp_path / "x.json"
  run.one_run((task, policy, 0, out))
  r = json.loads(out.read_text())
  assert r["plan"]["n_updates"] == 60 and len(r["losses"]) == 50
  n = dict(Diffusion=20, ACT=21).get(policy.split(",")[0], 1)
  if "k=1" not in policy:
    assert np.shape(r["probe"]["plans"])[:2] == (n, 20)
  if (task, policy) == ("obstacle", "Diffusion"):
    assert set(r["probe"]["denoising"]) == {"50", "30", "15", "0"}


def test_sides_of_a_path():
  from sides import crossing, path, touches
  # five steps up and to the right, then up; clipped to steps of 0.1
  plan = np.array([[1.0, 1.0]] * 5 + [[0.0, 3.0]] * 8)
  p = path(plan, np.array([0.0, -1.0]))
  np.testing.assert_allclose(p[5], [0.5, -0.5], atol=1e-6)
  np.testing.assert_allclose(p[-1], [0.5, 0.3], atol=1e-6)
  assert abs(crossing(p) - 0.5) < 1e-6 and not touches(p)
  # between (0.0, -0.1) and (0.4, 0.3), y = 0 is reached at x = 0.1
  assert abs(crossing([[0.0, -0.1], [0.4, 0.3]]) - 0.1) < 1e-12
  straight = path(np.tile([0.0, 1.0], (12, 1)), np.array([0.0, -1.0]))
  assert touches(straight) and abs(crossing(straight)) < 1e-9
  assert crossing(straight[:5]) is None
