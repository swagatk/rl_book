"""
Helpers shared by the Chapter 6 scripts. The replay buffer and the
seeding, evaluation and provenance functions are those of Chapter 5.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "chap05"))

from dqn_utils import evaluate, provenance, seed_everything  # noqa: E402,F401
from buffer import ReplayBuffer, unpack  # noqa: E402,F401

import keras  # noqa: E402


def dense_network(n_inputs, n_outputs, hidden, activation="relu",
                  last_scale=1.0):
  """Fully connected network with linear outputs. last_scale scales
  the initial weights of the last layer (small: outputs start near
  0)."""
  last = keras.initializers.VarianceScaling(last_scale)
  layers = [keras.layers.Input(shape=(int(n_inputs),))]
  layers += [keras.layers.Dense(n, activation=activation)
             for n in hidden]
  layers += [keras.layers.Dense(int(n_outputs),
                                kernel_initializer=last)]
  return keras.Sequential(layers)
