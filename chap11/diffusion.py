"""
Diffusion Policy for state observations: a transformer learns to remove
noise from chunks of actions. The layers are those of ACT (Chapter 10).
"""
import os
import sys

import keras
import numpy as np
import tensorflow as tf

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "chap10"))

from act import Block, positions  # noqa: E402


def cosine_schedule(n_steps):
  """alpha_bar[k] for k = 0 (no noise) to n_steps (only noise)."""
  f = np.cos((np.arange(n_steps + 1) / n_steps + 0.008) / 1.008
             * np.pi / 2)**2
  beta = np.minimum(1 - f[1:] / f[:-1], 0.999)
  return np.append(1.0, np.cumprod(1 - beta)).astype(np.float32)


class Denoiser(keras.Model):
  """Predicts the noise in a chunk of actions from the noisy chunk,
  the diffusion step k and the last n_obs states."""
  def __init__(self, n_states, n_actions, chunk=20, n_obs=1, d=64,
               n_heads=4, n_layers=2, n_steps=50):
    super().__init__()
    dense = keras.layers.Dense
    self.from_state, self.from_action = dense(d), dense(d)
    self.from_step = keras.Sequential([dense(d, "relu"), dense(d)])
    self.decoder = [Block(d, n_heads, True) for _ in range(n_layers)]
    self.to_noise = dense(n_actions)
    self.step_table = positions(n_steps + 1, d)
    self.action_positions = positions(chunk, d)
    self.state_positions = positions(n_obs, d)
    self(tf.zeros((1, chunk, n_actions)), tf.zeros(1, tf.int32),
         tf.zeros((1, n_obs, n_states)))       # creates the weights

  def call(self, noisy, k, states):
    step = self.from_step(tf.gather(self.step_table, k))
    states = self.from_state(states) + self.state_positions
    memory = tf.concat([states, step[:, None]], axis=1)
    x = self.from_action(noisy) + self.action_positions
    for block in self.decoder:
      x = block(x, memory)
    return self.to_noise(x)


class DiffusionAgent:
  def __init__(self, n_states, n_actions, chunk=20, n_obs=1, n_steps=50,
               lr=1e-3, batch=256, seed=0, **model):
    self.net = Denoiser(n_states, n_actions, chunk, n_obs,
                        n_steps=n_steps, **model)
    self.chunk, self.n_obs, self.n_steps = chunk, n_obs, n_steps
    self.n_actions, self.lr, self.batch = n_actions, lr, batch
    self.alpha_bar = cosine_schedule(n_steps)
    self.rng = np.random.default_rng(seed)
    self.set_sampler()

  def set_data(self, demos):
    """demos: a list of (states, actions), one pair per episode."""
    s = np.concatenate([s for s, _ in demos])
    self.scale = np.float32(s.mean(0)), np.float32(s.std(0) + 1e-2)
    states, chunks = [], []
    for s, a in demos:
      t = np.arange(len(s))[:, None]
      before = np.maximum(t + np.arange(1 - self.n_obs, 1), 0)
      after = np.minimum(t + np.arange(self.chunk), len(s) - 1)
      states.append(((s - self.scale[0]) / self.scale[1])[before])
      chunks.append(a[after])   # after the end: the last action
    self.data = [np.concatenate(x).astype(np.float32)
                 for x in (states, chunks)]

  def fit(self, n_updates):
    weights = self.net.trainable_variables
    self.optimizer = keras.optimizers.Adam(
        keras.optimizers.schedules.CosineDecay(self.lr, n_updates),
        global_clipnorm=10.0, use_ema=True, ema_momentum=0.995)
    self.optimizer.build(weights)
    update = tf.function(self.update, jit_compile=True)
    losses = []
    for _ in range(n_updates):
      i = self.rng.integers(len(self.data[0]), size=self.batch)
      k = self.rng.integers(1, self.n_steps + 1, size=self.batch)
      noise = self.rng.normal(
          size=(self.batch, *self.data[1].shape[1:]))
      losses.append(update(self.data[0][i], self.data[1][i],
                           np.int32(k), np.float32(noise)))
    # use the moving average of the weights from now on
    self.optimizer.finalize_variable_values(weights)
    return np.array(losses)

  def update(self, states, actions, k, noise):
    alpha_bar = tf.gather(self.alpha_bar, k)[:, None, None]
    noisy = (tf.sqrt(alpha_bar) * actions
             + tf.sqrt(1 - alpha_bar) * noise)
    with tf.GradientTape() as tape:
      loss = tf.reduce_mean((self.net(noisy, k, states) - noise)**2)
    weights = self.net.trainable_variables
    self.optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
    return loss

  def set_sampler(self, n_sample=None, eta=1.0):
    """DDPM: all steps and eta = 1. DDIM: fewer steps and eta = 0."""
    n_sample = n_sample or self.n_steps
    self.path = np.linspace(self.n_steps, 0, n_sample + 1).round()
    self.path, self.eta = self.path.astype(np.int32), eta
    self.sample = tf.function(self.denoise, jit_compile=True)

  def denoise(self, states, noise):
    """noise: (1 + number of steps, batch, chunk, n_actions)."""
    x, n = noise[0], noise.shape[1]
    path = tf.constant(self.path)
    for i in tf.range(len(self.path) - 1):
      now = tf.gather(self.alpha_bar, path[i])
      later = tf.gather(self.alpha_bar, path[i + 1])
      eps = self.net(x, tf.fill([n], path[i]), states)
      clean = (x - tf.sqrt(1 - now) * eps) / tf.sqrt(now)
      clean = tf.clip_by_value(clean, -1.0, 1.0)
      eps = (x - tf.sqrt(now) * clean) / tf.sqrt(1 - now)
      var = self.eta**2 * (1 - later) / (1 - now) * (1 - now / later)
      x = (tf.sqrt(later) * clean + tf.sqrt(1 - later - var) * eps
           + tf.sqrt(var) * noise[i + 1])
    return x

  def predict(self, states, n=1):
    """n random chunks for the last n_obs states."""
    x = np.float32((states - self.scale[0]) / self.scale[1])
    noise = self.rng.normal(
        size=(len(self.path), n, self.chunk, self.n_actions))
    return self.sample(np.repeat(x[None], n, axis=0),
                       np.float32(noise)).numpy()


class RecedingRunner:
  """Predicts a chunk, executes its first n_execute actions, and then
  predicts a new one from the last states."""
  def __init__(self, agent, n_execute=None):
    self.agent, self.n_execute = agent, n_execute or agent.chunk
    self.reset()

  def reset(self):              # at the start of every episode
    self.t, self.states = 0, []

  def act(self, state):
    # before the first state: copies of it
    states = self.states or [state] * self.agent.n_obs
    self.states = states + [state]
    self.states = self.states[-self.agent.n_obs:]
    if self.t % self.n_execute == 0:
      self.plan = self.agent.predict(np.array(self.states))[0]
    action = self.plan[self.t % self.n_execute]
    self.t += 1
    return action
