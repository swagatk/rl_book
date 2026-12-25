"""
Tabular Dyna-Q. The agent is the Q-learning agent of Chapter 4, which also
learns a model of the environment and uses it for extra updates.
"""
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "chap04"))
from qlearn import QLearningAgent  # noqa: E402


class DynaQAgent(QLearningAgent):
  def __init__(self, env, n_planning=10, **kwargs):
    super().__init__(env, **kwargs)
    self.n_planning = n_planning
    self.model = {}    # (s, a) -> what happened after a in s
    self.pairs = []    # all (s, a) in the model

  def update(self, s, a, r, s_next, terminated):
    super().update(s, a, r, s_next, terminated)       # Q-learning
    self.learn_model(s, a, (r, s_next, terminated))
    for i in self.rng.integers(len(self.pairs),
                               size=self.n_planning):
      s, a = self.pairs[i]                            # planning
      super().update(s, a, *self.predict(s, a))

  def learn_model(self, s, a, outcome):
    if (s, a) not in self.model:
      self.pairs.append((s, a))
    self.model[s, a] = outcome        # keep only the last outcome

  def predict(self, s, a):
    return self.model[s, a]


class SamplingDynaQAgent(DynaQAgent):
  """For random environments: remembers every outcome of (s, a) and
  draws one of them, so frequent outcomes are drawn more often."""
  def learn_model(self, s, a, outcome):
    if (s, a) not in self.model:
      self.pairs.append((s, a))
      self.model[s, a] = []
    self.model[s, a].append(outcome)

  def predict(self, s, a):
    outcomes = self.model[s, a]
    return outcomes[self.rng.integers(len(outcomes))]
