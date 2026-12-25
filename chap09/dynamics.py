"""
A learned model of the environment: an ensemble of neural networks that
predict the change of the state and the reward.
"""
import keras
import numpy as np
import tensorflow as tf

from mb_utils import dense_network


class EnsembleModel:
  def __init__(self, n_states, n_actions, n_models=5,
               hidden=(64, 64), lr=1e-3, batch_size=64, seed=0):
    self.n_models, self.batch_size = n_models, batch_size
    self.rng = np.random.default_rng(seed)
    n_in, n_out = n_states + n_actions, n_states + 1
    self.nets = [dense_network(n_in, n_out, hidden, "swish")
                 for _ in range(n_models)]
    self.optimizer = keras.optimizers.Adam(lr)
    # mean and standard deviation of the inputs and the targets
    self.x_mean, self.x_std = tf.Variable(tf.zeros(n_in)), \
        tf.Variable(tf.ones(n_in))
    self.y_mean, self.y_std = tf.Variable(tf.zeros(n_out)), \
        tf.Variable(tf.ones(n_out))

  def predict(self, k, s, a):
    """Next state and reward according to network k."""
    x = (tf.concat([s, a], axis=1) - self.x_mean) / self.x_std
    y = self.nets[k](x) * self.y_std + self.y_mean
    return s + y[:, :-1], y[:, -1]

  def fit(self, s, a, r, s_next, n_updates):
    x = np.concatenate([s, a], axis=1).astype(np.float32)
    y = np.concatenate([s_next - s, r[:, None]],
                       axis=1).astype(np.float32)
    for data, mean, std in [(x, self.x_mean, self.x_std),
                            (y, self.y_mean, self.y_std)]:
      mean.assign(data.mean(axis=0))
      std.assign(data.std(axis=0) + 1e-6)
    x = (x - self.x_mean.numpy()) / self.x_std.numpy()
    y = (y - self.y_mean.numpy()) / self.y_std.numpy()
    losses = []
    for _ in range(n_updates):   # each network gets its own batch
      i = self.rng.integers(len(x), size=(self.n_models,
                                          self.batch_size))
      losses.append(self.update(x[i], y[i]))
    return float(np.mean(losses[-100:]))

  @tf.function(jit_compile=True)
  def update(self, x, y):
    with tf.GradientTape() as tape:
      errors = [tf.reduce_mean((net(x[k]) - y[k])**2)
                for k, net in enumerate(self.nets)]
      loss = tf.add_n(errors)
    weights = [w for net in self.nets
               for w in net.trainable_variables]
    self.optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
    return loss / self.n_models
