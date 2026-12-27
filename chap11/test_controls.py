"""Tests of the control experiments.

Usage (from the repository root):  python -m pytest chap11
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import controls
from act import ACTAgent
from experts import collect
from obstacle import Obstacle, ObstacleExpert
from sac_utils import seed_everything


@pytest.fixture(scope="module")
def demos():
  return collect(Obstacle(), ObstacleExpert(), 3)


def make(kind, demos):
  seed_everything(0)
  agent = kind(3, 2, chunk=4, d=16, n_layers=1, batch=8)
  agent.set_data(demos)
  return agent


def test_same_training_as_diffusion_policy(demos, monkeypatch):
  """Same settings of the optimiser as DiffusionAgent, all weights are
  trained, and the policy uses the average of the weights."""
  from diffusion import DiffusionAgent
  agent = make(controls.SameTrainingACT, demos)
  finalize = controls.keras.optimizers.Adam.finalize_variable_values
  seen = {}

  def spy(self, weights):
    seen["last"] = [np.array(w) for w in weights]
    seen["average"] = [np.array(w) for w in
                       self._model_variables_moving_average]
    finalize(self, weights)
  monkeypatch.setattr(controls.keras.optimizers.Adam,
                      "finalize_variable_values", spy)
  agent.fit(30)
  weights = [np.array(w) for w in agent.net.trainable_variables]
  assert len(weights) == len(seen["average"])
  for w, average in zip(weights, seen["average"]):
    np.testing.assert_allclose(w, average)
  assert any(np.abs(w - last).max() > 1e-4
             for w, last in zip(weights, seen["last"]))
  other = DiffusionAgent(3, 2, chunk=4, d=16, n_layers=1, batch=8)
  other.set_data(demos)
  other.fit(30)
  a, b = agent.optimizer.get_config(), other.optimizer.get_config()
  a.pop("name"), b.pop("name")
  assert str(a) == str(b)


def test_same_training_changes_only_the_optimiser(demos):
  """The first loss, before any update, is that of ACT."""
  first = [make(kind, demos).fit(1)[0]
           for kind in (ACTAgent, controls.SameTrainingACT)]
  np.testing.assert_allclose(first[0], first[1], rtol=1e-5)


def test_padded(demos):
  old, new = make(ACTAgent, demos), make(controls.PaddedACT, demos)
  assert (old.data[2] == 0).sum() == 3 * (1 + 2 + 3)
  assert (new.data[2] == 1).all()
  np.testing.assert_array_equal(old.data[1], new.data[1])


@pytest.mark.parametrize("action,expected", [
    ((0, 1), "crash"), ((0, 0), "missed"), ((1, 0), "missed")])
def test_endings(action, expected):
  class Constant:
    def reset(self):
      pass

    def act(self, state):
      return np.array(action, np.float32)
  result = controls.endings(Obstacle(), Constant(), 5)
  assert result[expected] == 1.0
  assert sum(result.values()) == pytest.approx(1.0)


def test_endings_of_the_expert():
  class Expert(ObstacleExpert):
    def reset(self):
      super().reset(np.random.default_rng(0))
  assert controls.endings(Obstacle(), Expert(), 5)["success_rate"] == 1.0


def test_random_z_in_every_step(demos):
  runners = controls.make_runners(make(ACTAgent, demos))
  runner, state = runners["random z, first action"], np.zeros(3)
  runner.reset()
  assert np.abs(runner.act(state) - runner.act(state)).max() > 1e-6


def test_planned_runs():
  from settings import POLICIES, TASKS
  assert len(controls.RUNS) == len(set(controls.RUNS)) == 11
  for task, policy in controls.RUNS:
    assert task in TASKS
    assert policy in POLICIES or policy in controls.CONTROLS


def test_stored_results():
  """The policies that were trained again are those of the main runs, and
  the three endings of the episodes add up to one."""
  import json
  results = controls.HERE / "results"
  main, new = [json.loads((results / name).read_text())["runs"] for name in
               ("diffusion_results.json", "controls.json")]
  main = {(r["task"], r["policy"], r["seed"]): r["results"] for r in main}
  assert len(new) == 55
  compared = 0
  for r in new:
    old = main.get((r["task"], r["policy"], r["seed"]), {})
    for mode in old.keys() & r["results"].keys():
      assert (r["results"][mode]["success_rate"]
              == old[mode]["success_rate"])
      compared += 1
    if r["task"] == "obstacle":
      for x in r["results"].values():
        assert x["success_rate"] + x["crash"] + x["missed"] == pytest.approx(1)
  assert compared == 5 * (3 * 5 + 2 * 4 + 3)


def test_rows_of_act_in_the_tables():
  """The two ways with random z are in the right columns."""
  import make_table
  rate = lambda x: {"success_rate": x}
  row = make_table.rows_of("ACT", [{"results": {
      "whole chunk": rate(0.1), "half chunk": rate(0.2),
      "first action": rate(0.3), "ensemble": rate(0.4),
      "random z": rate(0.5), "random z, first action": rate(0.6)}}], None)
  assert [[c.strip()[:4] for c in r.split("&")[1:]] for r in row] == [
      ["0.10", "0.20", "0.30", "0.40"], ["0.50", "--", "0.60", "-- \\"]]
