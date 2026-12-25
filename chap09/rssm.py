"""
The world model of Dreamer: a recurrent state space model (RSSM) with a
decoder and a reward model. The random part of the latent state is
Gaussian (as in DreamerV1) or categorical (as in DreamerV2 and V3).
"""
import keras
import numpy as np
import tensorflow as tf

from mb_utils import dense_network


class Gaussian:                 # z = mean + std * noise
  def __init__(self, size=16):
    self.size = size
    self.n_params = 2 * size

  def split(self, params):
    mean, std = tf.split(params, 2, axis=-1)
    return mean, tf.nn.softplus(std) + 0.1

  def sample(self, params, noise):
    mean, std = self.split(params)
    return mean + std * noise

  def kl(self, p, q):
    """KL(p || q), summed over the components of z."""
    (m1, s1), (m2, s2) = self.split(p), self.split(q)
    return tf.reduce_sum(tf.math.log(s2 / s1) - 0.5 + (
        s1**2 + (m1 - m2)**2) / (2 * s2**2), axis=-1)

  def noise(self, rng, *shape):
    return rng.normal(size=(*shape, self.size)).astype(np.float32)


class Categorical:              # several one-hot vectors
  def __init__(self, n_variables=8, n_classes=16):
    self.shape = (n_variables, n_classes)
    self.size = self.n_params = n_variables * n_classes

  def log_probs(self, params):
    logits = tf.reshape(params, (-1, *self.shape))
    probs = 0.99 * tf.nn.softmax(logits) + 0.01 / self.shape[1]
    return tf.math.log(probs)

  def sample(self, params, noise):
    log_p = self.log_probs(params)
    best = tf.argmax(log_p + tf.reshape(noise, tf.shape(log_p)), -1)
    one_hot, p = tf.one_hot(best, self.shape[1]), tf.exp(log_p)
    # straight-through: the value is one_hot, the gradient that of p
    z = one_hot + p - tf.stop_gradient(p)
    return tf.reshape(z, (-1, self.size))

  def kl(self, p, q):
    p, q = self.log_probs(p), self.log_probs(q)
    return tf.reduce_sum(tf.exp(p) * (p - q), axis=[-2, -1])

  def noise(self, rng, *shape):  # argmax(log p + Gumbel) ~ p
    return rng.gumbel(size=(*shape, self.size)).astype(np.float32)


class WorldModel(keras.Model):
  def __init__(self, n_obs, n_actions, latent, n_h=64,
               hidden=(64, 64), kl_scale=0.1, free_nats=1.0):
    super().__init__()
    self.latent, self.n_h = latent, n_h
    self.kl_scale, self.free_nats = kl_scale, free_nats
    n_z, n_params = latent.size, latent.n_params
    self.mix = dense_network(n_z + n_actions, n_h, (), "swish")
    self.gru = keras.layers.GRUCell(n_h)
    self.gru.build((None, n_h))
    self.prior = dense_network(n_h, n_params, hidden, "swish")
    self.posterior = dense_network(n_h + n_obs, n_params, hidden,
                                   "swish")
    self.decoder = dense_network(n_h + n_z, n_obs, hidden, "swish")
    self.reward = dense_network(n_h + n_z, 1, hidden, "swish")

  def start(self, n):
    return tf.zeros((n, self.n_h)), tf.zeros((n, self.latent.size))

  def recur(self, state, action):              # h_t
    h, z = state
    x = tf.nn.swish(self.mix(tf.concat([z, action], axis=1)))
    return self.gru(x, [h])[0]

  def imagine(self, state, action, noise):     # z_t from h_t only
    h = self.recur(state, action)
    return h, self.latent.sample(self.prior(h), noise)

  def observe(self, state, action, obs, noise):   # z_t also sees o_t
    h = self.recur(state, action)
    params = self.posterior(tf.concat([h, obs], axis=1))
    return (h, self.latent.sample(params, noise)), params

  def sequence_loss(self, obs, action, reward, first, noise):
    """All inputs have the shape (batch, time, ...). action[:, t] is
    the action BEFORE obs[:, t], and reward[:, t] came with it."""
    state = self.start(len(obs))
    states, loss_obs, loss_reward, loss_kl = [], 0.0, 0.0, 0.0
    length = obs.shape[1]
    for t in range(length):
      keep = 1.0 - first[:, t, None]     # forget the last episode
      state = [keep * x for x in state]
      state, post = self.observe(state, keep * action[:, t],
                                 obs[:, t], noise[:, t])
      x = tf.concat(state, axis=1)
      loss_obs += tf.reduce_sum((self.decoder(x) - obs[:, t])**2, 1)
      loss_reward += keep[:, 0] * (
          self.reward(x)[:, 0] - reward[:, t])**2
      prior = self.prior(state[0])
      # the prior learns faster than the posterior (KL balancing)
      stop = tf.stop_gradient
      loss_kl += 0.8 * tf.maximum(
          self.latent.kl(stop(post), prior), self.free_nats)
      loss_kl += 0.2 * tf.maximum(
          self.latent.kl(post, stop(prior)), self.free_nats)
      states.append(state)
    parts = [tf.reduce_mean(x) / length
             for x in (loss_obs, loss_reward, loss_kl)]
    h, z = [tf.concat(x, axis=0) for x in zip(*states)]
    total = parts[0] + parts[1] + self.kl_scale * parts[2]
    return total, (h, z), parts
