"""
Tests for the Chapter 2 dynamic-programming code.
Run from the repository root:  python -m pytest chap02 -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from dp_utils import make_env, run_episodes            # noqa: E402
from policy_iteration_1 import PolicyIterationAgent    # noqa: E402
from policy_iteration_2 import PolicyIterationAgent2   # noqa: E402
from policy_iteration_3 import PolicyIterationAgent3   # noqa: E402
from value_iteration import ValueIterationAgent        # noqa: E402

GAMMA = 0.99


def exact_policy_value(env, policy, gamma=GAMMA):
  """Solve V = r_pi + gamma C_pi V as a linear system (independent of the agents)."""
  n = env.observation_space.n
  r_pi, C_pi = np.zeros(n), np.zeros((n, n))
  for s in range(n):
    for prob, s2, reward, done in env.unwrapped.P[s][int(policy[s])]:
      r_pi[s] += prob * reward
      if not done:
        C_pi[s, s2] += prob
  return np.linalg.solve(np.eye(n) - gamma * C_pi, r_pi)


@pytest.fixture(scope="module")
def frozenlake_vi():
  env = make_env("frozenlake")
  agent = ValueIterationAgent(env, gamma=GAMMA)
  value = agent.value_iteration()
  return env, agent, value, agent.extract_policy(value)


def test_value_iteration_matches_exact_value_of_its_policy(frozenlake_vi):
  env, _, value, policy = frozenlake_vi
  np.testing.assert_allclose(value, exact_policy_value(env, policy), atol=1e-7)


def test_value_iteration_satisfies_bellman_optimality(frozenlake_vi):
  env, agent, value, _ = frozenlake_vi
  for s in range(env.observation_space.n):
    best = max(agent.q_value(value, s, a) for a in range(env.action_space.n))
    assert abs(best - value[s]) < 1e-8


def test_all_policy_iteration_variants_reach_the_optimal_value(frozenlake_vi):
  env, _, value, _ = frozenlake_vi
  policies = [PolicyIterationAgent(env, gamma=GAMMA).policy_iteration(),
              np.argmax(PolicyIterationAgent2(env, gamma=GAMMA).policy_iteration(), axis=1),
              PolicyIterationAgent3(env, gamma=GAMMA, seed=0).policy_iteration()]
  for policy in policies:
    np.testing.assert_allclose(exact_policy_value(env, policy), value, atol=1e-7)


def test_stochastic_policy_rows_are_distributions():
  env = make_env("frozenlake")
  policy = PolicyIterationAgent2(env, gamma=GAMMA).policy_iteration()
  assert policy.shape == (16, 4)
  np.testing.assert_allclose(policy.sum(axis=1), 1.0)
  assert (policy >= 0).all()


def test_taxi_values_respect_terminal_transitions():
  # Taxi pays +20 at most once, at the end; without stopping at terminal
  # transitions the values grow to several hundred.
  env = make_env("taxi")
  agent = PolicyIterationAgent3(env, gamma=GAMMA, seed=0)
  r, C = agent.model_arrays()
  policy = agent.policy_iteration()
  value = agent.policy_evaluation(policy, r, C)
  assert value.max() <= 20 + 1e-9
  np.testing.assert_allclose(value, exact_policy_value(env, policy), atol=1e-7)


def test_value_and_policy_iteration_agree_on_taxi():
  env = make_env("taxi")
  vi = ValueIterationAgent(env, gamma=GAMMA)
  value = vi.value_iteration()
  pi_policy = PolicyIterationAgent3(env, gamma=GAMMA, seed=0).policy_iteration()
  np.testing.assert_allclose(exact_policy_value(env, pi_policy), value, atol=1e-7)


def test_run_episodes_counts_truncation_and_is_seeded():
  env = make_env("taxi")
  env.action_space.seed(0)
  res = run_episodes(env, lambda s: env.action_space.sample(), n_episodes=20, seed=0)
  assert res["mean_steps"] <= 200        # Taxi-v4 time limit
  assert res["truncated_rate"] > 0
  env.action_space.seed(0)
  again = run_episodes(env, lambda s: env.action_space.sample(), n_episodes=20, seed=0)
  assert again == res


def test_success_needs_termination_with_reward():
  env = make_env("frozenlake")
  res = run_episodes(env, lambda s: 0, n_episodes=10, seed=0)   # always "left"
  assert 0.0 <= res["success_rate"] <= 1.0
  assert res["success_rate"] == pytest.approx(res["mean_return"])   # reward is 1 only at the goal


@pytest.mark.slow
def test_loop_based_policy_iteration_on_taxi():
  env = make_env("taxi")
  value = ValueIterationAgent(env, gamma=GAMMA).value_iteration()
  policy = PolicyIterationAgent(env, gamma=GAMMA).policy_iteration()
  np.testing.assert_allclose(exact_policy_value(env, policy), value, atol=1e-7)


def test_wilson_interval_known_value():
  from make_table import wilson
  lo, hi = wilson(0.5, 100)
  assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
  lo, hi = wilson(1.0, 1000)
  assert hi == pytest.approx(1.0) and 0.99 < lo < 1.0


def test_make_table_rows_and_intervals():
  from make_table import make_table
  data = {"provenance": {"git_commit": "abc", "gymnasium": "1.4.0"},
          "results": [{"env": "taxi", "method": "Value iteration", "episodes": 100,
                       "mean_return": 8.0, "std_return": 2.0, "success_rate": 1.0,
                       "mean_steps": 13.0, "truncated_rate": 0.0}]}
  table = make_table(data)
  assert "$8.00 \\pm 0.39$" in table          # 1.96 * 2 / sqrt(100) = 0.392
  assert "Taxi & Value iteration" in table
  assert "& 13.0 & 0.000 \\\\" in table
