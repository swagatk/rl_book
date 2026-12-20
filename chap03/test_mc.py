"""Tests for the Chapter 3 code: python -m pytest chap03"""
import numpy as np
import pytest

import blackjack_exact as bj
from mc_control import MCControlAgent
from mc_prediction import mc_predict, q_to_v, sample_policy, sample_policy_probs
from mc_utils import compute_returns, generate_episode, make_env


class Discrete1:
  n = 1


class ScriptedEnv:
  """Always in state 'A', one action; rewards 1, 1, 1, then the end."""
  action_space = Discrete1()

  def reset(self, seed=None):
    self.t = 0
    return "A", {}

  def step(self, action):
    self.t += 1
    return "A", 1.0, self.t == 3, False, {}


def test_returns_are_discounted_from_each_step():
  episode = [("s0", 0, 1.0), ("s1", 0, 0.0), ("s2", 0, 2.0)]
  # G2 = 2, G1 = 0 + 0.5 * 2 = 1, G0 = 1 + 0.5 * 1 = 1.5
  assert compute_returns(episode, gamma=0.5) == [1.5, 1.0, 2.0]


def test_first_visit_and_every_visit_differ_on_repeated_states():
  # returns after each of the three visits: 3, 2, 1
  Q1, N1 = mc_predict(ScriptedEnv(), lambda s, rng: 0, 5, first_visit=True)
  Qe, Ne = mc_predict(ScriptedEnv(), lambda s, rng: 0, 5, first_visit=False)
  assert Q1["A"][0] == pytest.approx(3.0) and N1["A"][0] == 5
  assert Qe["A"][0] == pytest.approx(2.0) and Ne["A"][0] == 15


def test_blackjack_never_repeats_a_state():
  # so first-visit and every-visit give identical estimates
  Q1, _ = mc_predict(make_env(), sample_policy, 5000, first_visit=True)
  Qe, _ = mc_predict(make_env(), sample_policy, 5000, first_visit=False)
  assert Q1.keys() == Qe.keys()
  for s in Q1:
    assert np.array_equal(Q1[s], Qe[s])


def test_episodes_are_reproducible():
  env = make_env()
  a = [generate_episode(env, sample_policy, np.random.default_rng(1), seed=i)
       for i in range(50)]
  b = [generate_episode(env, sample_policy, np.random.default_rng(1), seed=i)
       for i in range(50)]
  assert a == b


def test_exact_dp_is_self_consistent():
  Q, V, v_star = bj.evaluate(None)
  assert len(V) == 280
  best = bj.optimal_policy()
  _, Vp, v_pi = bj.evaluate(lambda s: (0.0, 1.0) if best[s] else (1.0, 0.0))
  assert v_pi == pytest.approx(v_star, abs=1e-12)
  for probs in [sample_policy_probs, lambda s: (0.5, 0.5), lambda s: (1, 0)]:
    _, Vo, v_other = bj.evaluate(probs)
    assert v_other < v_star
    assert all(Vo[s] <= V[s] + 1e-12 for s in V)


def test_environment_uses_the_plain_rules():
  # Gymnasium's registered default is sab=True; blackjack_exact assumes
  # sab=False: a natural against a dealer's three-card 21 is a draw
  env = make_env()
  assert env.unwrapped.sab is False and env.unwrapped.natural is False
  env.reset(seed=0)
  env.unwrapped.player, env.unwrapped.dealer = [1, 10], [10, 5, 6]
  assert env.step(0)[1] == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("name,probs,n", [
    ("stick", lambda s: (1.0, 0.0), 2_000_000),
    ("sample", sample_policy_probs, 200_000)])
def test_exact_values_match_simulation(name, probs, n):
  """The DP model of the rules agrees with Gymnasium's Blackjack-v1.
  With 2M episodes, 3.5 standard errors is about 0.0023, small enough
  to detect the sab=True rule (about +0.0034 for always-stick)."""
  env, rng = make_env(), np.random.default_rng(0)
  policy = lambda s, r: 0 if r.random() < probs(s)[0] else 1
  G = [sum(x[2] for x in generate_episode(env, policy, rng, seed=i))
       for i in range(n)]
  exact = bj.evaluate(probs)[2]
  assert abs(np.mean(G) - exact) < 3.5 * np.std(G) / np.sqrt(n)


@pytest.mark.slow
def test_mc_prediction_approaches_exact_values():
  _, V_exact, _ = bj.evaluate(sample_policy_probs)
  Q, N = mc_predict(make_env(), sample_policy, 100_000)
  V = q_to_v(Q, sample_policy_probs)
  # rarely visited states are noisy; check those seen 500 times or more
  err = [V[s] - V_exact[s] for s in V if N[s].sum() >= 500]
  assert len(err) > 100
  assert np.sqrt(np.mean(np.square(err))) < 0.05


def test_epsilon_decays_during_training():
  # regression: epsilon used to stay at 1.0 for the whole run
  agent = MCControlAgent(make_env(), decay=0.99, eps_min=0.01)
  agent.train(100)
  assert agent.epsilon == pytest.approx(0.99**100)
  agent.train(1000)
  assert agent.epsilon == 0.01


def test_greedy_action_ties_and_negative_values():
  agent = MCControlAgent(make_env(), epsilon=0.0)
  agent.Q[(15, 10, 0)] = np.array([-0.5, -0.2])
  rng = np.random.default_rng(0)
  assert {agent.epsilon_greedy((15, 10, 0), rng) for _ in range(20)} == {1}
  picks = {agent.epsilon_greedy((5, 5, 0), rng) for _ in range(50)}
  assert picks == {0, 1}                       # unvisited: random tie-break


def test_control_is_reproducible():
  a = MCControlAgent(make_env(), seed=3)
  b = MCControlAgent(make_env(), seed=3)
  a.train(2000)
  b.train(2000)
  assert a.greedy_policy() == b.greedy_policy()


def test_control_seeds_see_different_deals():
  # regression: seeds k and k+1 used to replay the same deals,
  # shifted by one episode
  hands = []
  for seed in [0, 1]:
    agent = MCControlAgent(make_env(), seed=seed)
    env = agent.env
    hands.append([env.reset()[0] for _ in range(50)])
  assert hands[0] != hands[1]
  assert hands[0][1:] != hands[1][:-1]


def test_figure_deals_match_the_environment_and_the_rules():
  from draw_states import deal, first_usable_ace_seed
  player, dealer, state = deal(1)               # the deal of Listing 3.2
  assert state == (20, 7, 0) and dealer[0] == 7
  seed = first_usable_ace_seed()
  player, dealer, state = deal(seed)
  assert state[2] == 1 and state[0] < 21 and 1 in player
  assert all(deal(s)[2][2] == 0 or deal(s)[2][0] == 21 for s in range(seed))
  for s in [1, seed]:                           # cards agree with the state
    player, dealer, state = deal(s)
    assert state == bj.observation(sum(player), 1 in player, dealer[0])
