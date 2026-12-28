"""
Tests for the Chapter 12 scripts.

Usage (from the repository root):  python -m pytest chap12
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import tensorflow as tf

import balance
import rlhf
from balance import (Human, T, ask, demonstrations, fallen, rollout,
                     true_return)
from pg_utils import seed_everything
from rlhf import (Policy, RewardModel, advantages, clone, dpo, dpo_loss,
                  log_probs, ppo, preference_loss)


@pytest.fixture(scope="module")
def episodes():
  seed_everything(0)
  policy = Policy(0)            # untrained: the pole falls early
  return rollout(policy.act, range(12)), rollout(policy.act, range(12))


def test_rollout(episodes):
  states, actions, up = episodes[0]
  assert states.shape == (12, T + 1, 4) and actions.shape == (12, T)
  assert up[:, 0].all() and not up[:, -1].any()
  for s, u in zip(states, up):
    n = int(u.sum())            # the action number n - 1 made it fall
    assert (np.diff(u) <= 0).all()
    assert not balance.fallen(s[:n]).any() and balance.fallen(s[n:]).all()
    assert (s[n:] == s[n]).all() and (s[n, [1, 3]] == 0).all()
  # the same start for the same seed, and another one for another seed
  np.testing.assert_array_equal(states[:, 0], episodes[1][0][:, 0])
  assert len(np.unique(states[:, 0], axis=0)) == 12


def test_rollout_moves_like_gymnasium():
  import gymnasium as gym
  env = gym.make("CartPole-v1")
  actions = [0, 1, 1, 0, 1, 0, 0, 1]
  it = iter(actions + [0] * T)
  states, _, _ = rollout(lambda s: np.array([next(it)]), [7])
  s, _ = env.reset(seed=7)
  for t, a in enumerate(actions):
    np.testing.assert_allclose(states[0, t], s, rtol=1e-6)
    s = env.step(a)[0]


def test_true_return():
  states = np.zeros((4, T + 1, 4))
  states[1, :, 0] = 1.0         # at the favourite place
  states[2, :, 0] = -1.5
  states[3, :, 0], states[3, 101:, 2] = 1.0, 0.3       # falls half-way
  np.testing.assert_allclose(true_return(states), [0.5, 1, 0, 0.5])


def test_human_follows_bradley_terry():
  a, b = np.zeros((20_000, T + 1, 4)), np.zeros((20_000, T + 1, 4))
  a[..., 0] = 0.1               # a return of 0.55 against 0.5
  p = 1 / (1 + np.exp(-20 * 0.05))
  human = Human(3)
  np.testing.assert_allclose(human.probability(a, b), p)
  assert human.prefers_first(a, b).mean() == pytest.approx(p, abs=0.015)
  np.testing.assert_allclose(human.probability(a, b)
                             + human.probability(b, a), 1)


def test_ask_sorts_the_pairs(episodes):
  first, second = episodes

  class Known:
    def prefers_first(self, a, b):
      return np.arange(len(a)) % 3 == 0
  winners, losers = ask(Known(), first, second)
  for i in range(12):
    w, l = (first, second) if i % 3 == 0 else (second, first)
    for k in range(3):
      np.testing.assert_array_equal(winners[k][i], w[k][i])
      np.testing.assert_array_equal(losers[k][i], l[k][i])


def test_demonstrations_balance_at_different_places():
  states, _, up = demonstrations(30)
  assert 0.4 < up[:, -1].mean() < 0.95      # good, but not perfect
  assert states[up[:, -1] > 0, -1, 0].std() > 0.3


def test_log_probs(episodes):
  states, actions, _ = episodes[0]
  policy = Policy(0)
  logp = log_probs(policy.net, states[:, :-1], actions).numpy()
  p = tf.nn.softmax(policy.net(states[2, 5:6])).numpy()[0]
  assert logp.shape == actions.shape
  assert np.exp(logp[2, 5]) == pytest.approx(p[actions[2, 5]], rel=1e-5)


def test_policy_samples_its_probabilities():
  policy, state = Policy(0), np.array([[0.5, 0.2, 0.1, -0.3]])
  policy.net.layers[-1].bias.assign([0.0, 1.0])
  p = tf.nn.softmax(policy.net(np.float32(state))).numpy()[0, 1]
  a = policy.act(np.repeat(state, 20_000, axis=0))
  assert a.mean() == pytest.approx(p, abs=0.015) and p > 0.6


def test_clone():
  seed_everything(0)
  states, actions, up = demonstrations(10)
  policy = Policy(0)
  losses = clone(policy, states, actions, up, n_updates=300)
  assert losses[:5].mean() == pytest.approx(np.log(2), abs=0.02)
  # 20% of the actions are random mistakes: no policy that sees only the
  # state can have a smaller loss than their entropy, on average
  floor = -0.2 * np.log(0.2) - 0.8 * np.log(0.8)
  assert floor - 0.03 < losses[-100:].mean() < 0.62


def test_preference_loss():
  d = np.float32([2.0, -1.0])
  expected = np.mean([np.log(1 + np.exp(-2)), np.log(1 + np.exp(1))])
  assert float(preference_loss(d)) == pytest.approx(expected, rel=1e-5)


def test_reward_model_uses_every_new_state(episodes):
  states = episodes[0][0]
  model = RewardModel()
  r = model.score(states).numpy()
  assert r.shape == (12, T)
  np.testing.assert_allclose(r[3, 9], model.net(states[3, 10:11])[0, 0],
                             rtol=1e-4)


def test_reward_model_learns_the_order():
  seed_everything(0)
  x = np.random.default_rng(0).uniform(-1, 1, (300, 2, 1))
  states = np.zeros((300, 2, T + 1, 4), np.float32)
  states[..., 0] = x
  states = np.where((x[:, :1] > x[:, 1:])[..., None], states, states[:, ::-1])
  model = RewardModel()
  losses = model.fit(states[:, 0], states[:, 1], n_updates=300)
  score = model.score(states.reshape(600, T + 1, 4)).numpy().sum(1)
  score = score.reshape(300, 2)
  assert losses[-20:].mean() < 0.3
  assert (score[:, 0] > score[:, 1]).mean() > 0.95


def test_advantages():
  r = np.float32([[1.0, 2.0, 3.0]])
  v = np.float32([[0.5, 0.4, 0.3, 0.2]])
  d = [1 + 0.9 * 0.4 - 0.5, 2 + 0.9 * 0.3 - 0.4, 3 + 0.9 * 0.2 - 0.3]
  expected = [d[0] + 0.72 * d[1] + 0.72**2 * d[2], d[1] + 0.72 * d[2], d[2]]
  np.testing.assert_allclose(advantages(r, v, 0.9, 0.8)[0], expected,
                             rtol=1e-6)


def test_dpo_loss_by_hand(episodes):
  policy, reference = Policy(0), Policy(0)
  winners, losers = episodes
  same = dpo_loss(reference.copy().net, reference.net, winners, losers, 0.3)
  assert float(same) == pytest.approx(np.log(2), rel=1e-5)
  ratio = []
  for s, a, up in (winners, losers):
    d = (log_probs(policy.net, s[:, :-1], a)
         - log_probs(reference.net, s[:, :-1], a)).numpy()
    ratio.append([sum(x[:int(u.sum())]) for x, u in zip(d, up)])
  margin = 0.3 * (np.array(ratio[0]) - ratio[1])
  loss = dpo_loss(policy.net, reference.net, winners, losers, 0.3)
  assert float(loss) == pytest.approx(np.log1p(np.exp(-margin)).mean(),
                                      rel=1e-4)


def test_dpo_ignores_actions_after_the_fall(episodes):
  policy, reference = Policy(0), Policy(0)
  (s, a, up), losers = episodes
  other = np.where(up > 0, a, 1 - a)
  x, y = [float(dpo_loss(policy.net, reference.net, (s, b, up), losers, 0.5))
          for b in (a, other)]
  assert (a != other).any() and x == pytest.approx(y, rel=1e-6)


def test_dpo_ranks_the_winners_higher(episodes):
  seed_everything(0)
  reference = Policy(0)
  policy = reference.copy()
  before = [w.numpy() for w in reference.net.weights]
  losses = dpo(policy, reference, *episodes, beta=1.0, n_updates=60, batch=8,
               lr=3e-3)
  assert losses[0] == pytest.approx(np.log(2), rel=1e-5)
  assert losses[-10:].mean() < 0.6
  margin = [tf.reduce_sum(up * (log_probs(policy.net, s[:, :-1], a) - log_probs(
      reference.net, s[:, :-1], a)), axis=1) for s, a, up in episodes]
  assert np.mean(margin[0]) > np.mean(margin[1])
  for w, old in zip(reference.net.weights, before):
    np.testing.assert_array_equal(w, old)              # it stays frozen


def test_ppo_learns_a_simple_reward_and_kl_holds_it_back():
  """A reward for the action "right", read off the speed of the cart."""
  seed_everything(0)
  reference = Policy(0)
  speed = lambda s: np.sign(s[:, 1:, 1])
  right, kl = {}, {}
  for beta in (0.0, 100.0):
    policy = ppo(reference.copy(), reference, speed, beta, n_iterations=8,
                 n_episodes=16)
    s, a, up = rollout(policy.act, range(50, 80))
    d = up * (log_probs(policy.net, s[:, :-1], a)
              - log_probs(reference.net, s[:, :-1], a)).numpy()
    right[beta] = (a * up).sum() / up.sum()
    kl[beta] = d.sum() / up.sum()
  assert right[0.0] > right[100.0] + 0.02
  assert kl[0.0] > 2 * kl[100.0]


def test_ppo_reward_is_centred_scaled_and_penalised(monkeypatch):
  """What the critic learns from, for a policy with known probabilities."""
  policy, reference = Policy(0), Policy(0)
  for p, b in ((policy, 1.0), (reference, 0.0)):
    p.net.layers[-1].kernel.assign(np.zeros(p.net.layers[-1].kernel.shape))
    p.net.layers[-1].bias.assign([0.0, b])
  seen, history = [], []
  reward = lambda s: 5 + s[:, 1:, 0]
  monkeypatch.setattr(rlhf, "advantages", lambda r, v, gamma: seen.append(
      (r.copy(), gamma)) or advantages(r, v, gamma))
  ppo(policy, reference, reward, beta=0.5, n_iterations=1, n_episodes=4,
      log=lambda s, r, d: history.append((s, r, d)))
  (states, r, _), (scaled, gamma) = history[0], seen[0]
  # log pi / pi_ref for the actions 0 and 1; nothing after a fall
  logp = np.log([1 / (1 + np.e), np.e / (1 + np.e)]) - np.log(0.5)
  penalty = (r - r.mean() - scaled * r.std() / (1 - gamma)) / 0.5
  up = ~fallen(states[:, :-1])
  assert gamma == 0.99 and not up.all()
  near = np.abs(penalty[..., None] - logp).min(-1)
  assert near[up].max() < 1e-3 and np.abs(penalty[~up]).max() < 1e-3
  assert len(np.unique(penalty[up].round(2))) == 2


def test_measured_kl():
  """Two policies with fixed probabilities have a known divergence."""
  from run_experiments import measure
  policy, start = Policy(0), Policy(1)
  for p, b in ((policy, 0.5), (start, 0.0)):
    p.net.layers[-1].kernel.assign(np.zeros(p.net.layers[-1].kernel.shape))
    p.net.layers[-1].bias.assign([0.0, b])
  p = 1 / (1 + np.exp(-0.5))
  step = p * np.log(p / 0.5) + (1 - p) * np.log((1 - p) / 0.5)
  up = rollout(policy.act, 30_000 + np.arange(100))[2].sum(1).mean()
  assert measure(policy, start, None, 30_000)["kl"] == pytest.approx(
      step * up, rel=0.35)


def test_exact_example():
  """DPO finds the policy of the formula (dpo_exact.py)."""
  import subprocess
  out = subprocess.run([sys.executable, "dpo_exact.py"], check=True, text=True,
                       capture_output=True, cwd=os.path.dirname(
                           os.path.abspath(__file__))).stdout
  lines = out.strip().splitlines()
  assert len(lines) == 3
  for line in lines:
    values = [np.array(x.split("]")[0].split(), float)
              for x in line.split("[")[1:]]
    np.testing.assert_allclose(values[0], values[1], atol=0.0015)


def test_experiment_seeds_do_not_overlap():
  from run_experiments import start_seeds
  from settings import N_DEMOS, SEEDS
  used = [start_seeds(s, part, 2000) for s in range(SEEDS)
          for part in (0, 1, 2, 9)]
  used += [1000 * s + np.arange(N_DEMOS) for s in range(SEEDS)]
  used += [30_000 + np.arange(100)]
  used = np.concatenate(used)
  assert len(np.unique(used)) == len(used)
  assert not ((used >= 10**6) & (used < 2 * 10**6)).any()    # those of PPO


def test_true_reward_is_the_true_return(episodes):
  from run_experiments import true_reward
  states = episodes[0][0]
  np.testing.assert_allclose(true_reward(states).mean(1),
                             true_return(states), rtol=1e-5)


def test_all_runs_are_known():
  from settings import QUICK, RUNS
  assert len(set(RUNS)) == len(RUNS) == 40 and set(QUICK) <= set(RUNS)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["start", "PPO", "DPO", "PPO, rounds",
                                    "PPO, longer",
                                    "clone winners", "true reward",
                                    "PPO, gamma 0.97", "DPO, longer"])
def test_one_run(method, tmp_path, monkeypatch):
  import json
  import run_experiments as run
  short = {"clone": 50, "dpo": 20}
  for name, n in short.items():
    f = getattr(rlhf, name)
    monkeypatch.setattr(rlhf, name, lambda *a, f=f, n=n, **k: f(
        *a, **{**k, "n_updates": n}))
  monkeypatch.setattr(rlhf, "ppo", lambda *a, f=rlhf.ppo, **k: f(
      *a, n_iterations=2, n_episodes=4, **k))
  out = tmp_path / "run.json"
  n_pairs = 0 if method == "true reward" else 40
  run.one_run((method, n_pairs, 0.1, 0, 30_000, out))
  record = json.loads(out.read_text())
  r = record["results"]
  assert 0 <= r["true"] <= 1 and 0 <= r["up"] <= 1
  assert ("learned" in r) == (n_pairs > 0)
  if method == "start":
    assert r["kl"] == 0
  if method in ("PPO, rounds", "PPO, longer"):
    assert len(record["rounds"]) == 3 and len(record["history"]) == 6
