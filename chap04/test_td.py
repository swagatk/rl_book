"""Tests for the Chapter 4 code: python -m pytest chap04"""
import os
import sys

import numpy as np
import pytest

from qlearn import QLearningAgent
from sarsa import SarsaAgent
from td_utils import make_env, run_episodes

HERE = os.path.dirname(os.path.abspath(__file__))


def test_q_learning_update_known_answer():
  agent = QLearningAgent(make_env("frozenlake"), alpha=0.5, gamma=0.9)
  agent.Q[3] = [1.0, 2.0, 0.0, 0.0]
  agent.update(0, 1, 1.0, 3, terminated=False)
  assert agent.Q[0, 1] == pytest.approx(0.5 * (1.0 + 0.9 * 2.0))


def test_no_future_value_after_termination_but_after_truncation():
  agent = QLearningAgent(make_env("frozenlake"), alpha=1.0, gamma=0.9)
  agent.Q[3] = [5.0, 5.0, 5.0, 5.0]
  agent.update(0, 0, 1.0, 3, terminated=True)
  assert agent.Q[0, 0] == 1.0
  agent.update(0, 0, 1.0, 3, terminated=False)   # truncated: bootstrap
  assert agent.Q[0, 0] == pytest.approx(1.0 + 0.9 * 5.0)


def test_sarsa_uses_the_next_action_not_the_max():
  agent = SarsaAgent(make_env("frozenlake"), alpha=1.0, gamma=0.9)
  agent.Q[3] = [1.0, 4.0, 0.0, 0.0]
  agent.update(0, 0, 0.0, 3, 0, terminated=False)
  assert agent.Q[0, 0] == pytest.approx(0.9 * 1.0)
  agent.update(0, 0, 0.0, 3, 0, terminated=True)
  assert agent.Q[0, 0] == 0.0


def test_greedy_choice_with_negative_values():
  # regression: the old code acted at random whenever max Q <= 0
  agent = QLearningAgent(make_env("taxi"), epsilon=0.0)
  agent.Q[7] = -np.arange(6.0) - 1.0             # best action is 0
  assert {agent.epsilon_greedy(7) for _ in range(20)} == {0}
  assert agent.greedy(7) == 0
  assert {agent.epsilon_greedy(8) for _ in range(100)} == set(range(6))


def test_epsilon_decays_once_per_episode():
  agent = QLearningAgent(make_env("frozenlake"), decay=0.9, eps_min=0.2)
  agent.train(3)
  assert agent.epsilon == pytest.approx(0.9**3)
  agent.train(100)
  assert agent.epsilon == 0.2


def test_episodes_respect_the_time_limit():
  agent = SarsaAgent(make_env("taxi"), seed=0)
  returns = agent.train(5)            # nearly random: hits the limit
  assert min(returns) >= -10 * 200


@pytest.mark.parametrize("Agent", [QLearningAgent, SarsaAgent])
def test_training_is_reproducible(Agent):
  a, b = Agent(make_env("taxi"), seed=4), Agent(make_env("taxi"), seed=4)
  assert a.train(200) == b.train(200)
  assert np.array_equal(a.Q, b.Q)


@pytest.mark.parametrize("Agent", [QLearningAgent, SarsaAgent])
def test_deterministic_frozen_lake_is_solved(Agent):
  env = make_env("frozenlake")
  agent = Agent(env, seed=2)
  agent.train(2000)
  res = run_episodes(env, agent.greedy, 100, 0)
  assert res["success_rate"] == 1.0 and res["mean_steps"] == 6.0


@pytest.mark.slow
def test_q_learning_matches_value_iteration_on_taxi():
  """Calibration: same return as Chapter 2's value iteration."""
  sys.path.insert(0, os.path.join(HERE, "..", "chap02"))
  from value_iteration import ValueIterationAgent
  env = make_env("taxi")
  vi = ValueIterationAgent(env).train_and_validate(200, 0)
  agent = QLearningAgent(env, seed=0)
  agent.train(20_000)
  ql = run_episodes(env, agent.greedy, 200, 0)
  assert ql["mean_return"] == pytest.approx(vi["mean_return"])


def test_table_reports_mean_and_range_over_seeds():
  sys.path.insert(0, HERE)
  from make_table import make_table
  runs = [{"env": e, "method": m, "mean_return": r, "success_rate": r}
          for e in ["frozenlake", "taxi"] for m in ["Q-learning", "SARSA"]
          for r in [1.0, 0.0, 1.0]]
  data = {"runs": runs, "provenance": {"git_commit": "x", "gymnasium": "y",
                                       "episodes": {"frozenlake": 10, "taxi": 20}}}
  table = make_table(data)
  assert "0.667 [0.000, 1.000]" in table and "2 of 3" in table
