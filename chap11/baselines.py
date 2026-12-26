"""
Policies to compare with Diffusion Policy: cloning with the squared error,
and ACT (Chapter 10) with a random z instead of z = 0.
"""
import numpy as np
import tensorflow as tf

import diffusion  # noqa: F401  (finds the folder of Chapter 10)
from act import ACTAgent, Runner


class SquaredErrorAgent(ACTAgent):
  """ACT without the latent variable, trained with the squared instead of
  the absolute error. It learns the mean of the demonstrations."""
  def __init__(self, *args, **options):
    super().__init__(*args, cvae=False, **options)

  @tf.function(jit_compile=True)
  def update(self, state, actions, valid, eps):
    with tf.GradientTape() as tape:
      error = (self.net.decode(state, None) - actions)**2
      loss = (tf.reduce_sum(error * valid[..., None])
              / (tf.reduce_sum(valid) * self.n_actions))
    weights = self.net.trainable_variables
    self.optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
    return loss, 0.0


class RandomZ:
  """Makes ACT draw z from its prior for every chunk."""
  def __init__(self, agent, seed=0):
    self.agent, self.chunk = agent, agent.chunk
    self.rng = np.random.default_rng(seed)

  def predict(self, state):
    z = self.rng.normal(size=(1, self.agent.net.n_z))
    return self.agent.predict(state, np.float32(z))


def act_runners(agent):
  """The ways to execute the chunks of ACT and of the simpler policies."""
  runners = {"whole chunk": Runner(agent)}
  if agent.chunk > 1:
    runners["half chunk"] = Runner(agent, agent.chunk // 2)
    runners["first action"] = Runner(agent, 1)
    runners["ensemble"] = Runner(agent, ensemble=True)
  if agent.net.cvae:
    runners["random z"] = Runner(RandomZ(agent))
  return runners
