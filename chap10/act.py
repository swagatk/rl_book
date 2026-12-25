"""
Action chunking with transformers (ACT) for state observations: a
conditional variational autoencoder (CVAE) whose encoder and decoder are
transformers. The decoder is the policy.
"""
import keras
import numpy as np
import tensorflow as tf


def positions(n, d):
  """Sine and cosine position embeddings, shape (n, d)."""
  angle = np.arange(n)[:, None] / 10_000 ** (np.arange(0, d, 2) / d)
  return np.stack([np.sin(angle), np.cos(angle)], -1).reshape(
      n, d).astype(np.float32)


class Attention(keras.layers.Layer):
  """Every row of x looks up information in all rows of memory."""
  def __init__(self, d, n_heads):
    super().__init__()
    self.d, self.n_heads = d, n_heads
    self.q, self.k, self.v, self.out = [keras.layers.Dense(d)
                                        for _ in range(4)]

  def split(self, x):           # (batch, heads, rows, d / heads)
    x = tf.reshape(x, (-1, x.shape[1], self.n_heads,
                       self.d // self.n_heads))
    return tf.transpose(x, (0, 2, 1, 3))

  def call(self, x, memory, valid=None):
    q, k, v = [self.split(f(y)) for f, y in
               ((self.q, x), (self.k, memory), (self.v, memory))]
    score = (tf.matmul(q, k, transpose_b=True)
             / (self.d // self.n_heads)**0.5)
    if valid is not None:       # do not look at rows after the end
      score += -1e9 * (1.0 - valid[:, None, None])
    y = tf.transpose(tf.matmul(tf.nn.softmax(score), v), (0, 2, 1, 3))
    return self.out(tf.reshape(y, (-1, x.shape[1], self.d)))


class Block(keras.layers.Layer):
  """One layer of a transformer: attention and a small network."""
  def __init__(self, d, n_heads, cross=False):
    super().__init__()
    norm = lambda: keras.layers.LayerNormalization(epsilon=1e-5)
    self.self_attention, self.norm1 = Attention(d, n_heads), norm()
    if cross:
      self.cross_attention, self.norm2 = Attention(d, n_heads), norm()
    self.net = keras.Sequential([keras.layers.Dense(2 * d, "relu"),
                                 keras.layers.Dense(d)])
    self.norm3 = norm()

  def call(self, x, memory=None, valid=None):
    x = self.norm1(x + self.self_attention(x, x, valid))
    if memory is not None:
      x = self.norm2(x + self.cross_attention(x, memory))
    return self.norm3(x + self.net(x))


class ACT(keras.Model):
  def __init__(self, n_states, n_actions, chunk=20, n_z=16, d=64,
               n_heads=4, n_layers=2, cvae=True):
    super().__init__()
    self.chunk, self.n_z, self.d, self.cvae = chunk, n_z, d, cvae
    dense = keras.layers.Dense
    if cvae:                    # only needed during training
      self.cls = self.add_weight(shape=(1, 1, d), name="cls")
      self.enc_state, self.enc_action = dense(d), dense(d)
      self.encoder = [Block(d, n_heads) for _ in range(n_layers)]
      self.to_z = dense(2 * n_z)
      self.from_z = dense(d)
    self.from_state = dense(d)
    self.queries = self.add_weight(shape=(1, chunk, d),
                                   name="queries")
    self.decoder = [Block(d, n_heads, True) for _ in range(n_layers)]
    self.to_action = dense(n_actions)

  def encode(self, state, actions, valid):
    """Mean and log variance of z; reads the demonstrated chunk."""
    n = tf.shape(state)[0]
    x = tf.concat([tf.repeat(self.cls, n, axis=0),
                   self.enc_state(state)[:, None],
                   self.enc_action(actions)], axis=1)
    x += positions(self.chunk + 2, self.d)
    valid = tf.concat([tf.ones((n, 2)), valid], axis=1)
    for block in self.encoder:
      x = block(x, valid=valid)
    return tf.split(self.to_z(x[:, 0]), 2, axis=1)

  def decode(self, state, z):
    """The policy: all actions of a chunk at once."""
    memory = self.from_state(state)[:, None]
    if self.cvae:
      memory = tf.concat([memory, self.from_z(z)[:, None]], axis=1)
    x = tf.repeat(self.queries, tf.shape(state)[0], axis=0)
    for block in self.decoder:
      x = block(x, memory)
    return self.to_action(x)


class ACTAgent:
  def __init__(self, n_states, n_actions, chunk=20, beta=0.01, lr=1e-3,
               batch=32, seed=0, **model):
    self.net = ACT(n_states, n_actions, chunk, **model)
    self.chunk, self.beta, self.batch = chunk, beta, batch
    self.rng = np.random.default_rng(seed)
    self.optimizer = keras.optimizers.Adam(lr, global_clipnorm=10.0)
    self.n_actions = n_actions

  def set_data(self, demos):
    """demos: a list of (states, actions), one pair per episode."""
    s, a = [np.concatenate(x) for x in zip(*demos)]
    self.scale = [np.float32(x) for x in (
        s.mean(0), s.std(0) + 1e-2, a.mean(0), a.std(0) + 1e-2)]
    s_mean, s_std, a_mean, a_std = self.scale
    states, chunks, valid = [], [], []
    for s, a in demos:
      i = np.arange(len(s))[:, None] + np.arange(self.chunk)
      states.append((s - s_mean) / s_std)
      # after the end of an episode: the last action, not valid
      chunks.append(((a - a_mean) / a_std)[np.minimum(i, len(s) - 1)])
      valid.append(i < len(s))
    self.data = [np.concatenate(x).astype(np.float32)
                 for x in (states, chunks, valid)]

  def fit(self, n_updates):
    losses = []
    for _ in range(n_updates):
      i = self.rng.integers(len(self.data[0]), size=self.batch)
      eps = self.rng.normal(size=(self.batch, self.net.n_z))
      losses.append(self.update(*[x[i] for x in self.data],
                                np.float32(eps)))
    return np.array(losses)

  @tf.function(jit_compile=True)
  def update(self, state, actions, valid, eps):
    with tf.GradientTape() as tape:
      z, kl = None, 0.0
      if self.net.cvae:
        mean, log_var = self.net.encode(state, actions, valid)
        z = mean + tf.exp(0.5 * log_var) * eps
        kl = 0.5 * tf.reduce_mean(tf.reduce_sum(
            mean**2 + tf.exp(log_var) - log_var - 1.0, axis=1))
      error = tf.abs(self.net.decode(state, z) - actions)
      l1 = (tf.reduce_sum(error * valid[..., None])
            / (tf.reduce_sum(valid) * self.n_actions))
      loss = l1 + self.beta * kl
    weights = self.net.trainable_variables
    self.optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
    return l1, kl

  @tf.function(jit_compile=True)
  def policy(self, state, z):
    s_mean, s_std, a_mean, a_std = self.scale
    x = self.net.decode((state - s_mean) / s_std, z)
    return tf.clip_by_value(a_mean + a_std * x, -1.0, 1.0)

  def predict(self, state, z=None):
    """The next chunk of actions. z = 0 is the mean of the prior."""
    z = np.zeros((1, self.net.n_z), np.float32) if z is None else z
    return self.policy(np.float32(state[None]), z)[0].numpy()


class Runner:
  """Turns chunks into actions. Without the ensemble, a new chunk is
  predicted after n_execute steps. With it, a chunk is predicted in
  every step, and all predictions for the present step are averaged
  with the weights exp(-m i), where i = 0 is the oldest one."""
  def __init__(self, agent, n_execute=None, ensemble=False, m=0.01):
    self.agent, self.ensemble, self.m = agent, ensemble, m
    self.n_execute = 1 if ensemble else n_execute or agent.chunk
    self.reset()

  def reset(self):              # at the start of every episode
    self.t, self.chunks = 0, []

  def act(self, state):
    if self.t % self.n_execute == 0:
      self.chunks.append((self.t, self.agent.predict(state)))
      self.chunks = self.chunks[-self.agent.chunk:]
    if self.ensemble:           # oldest first
      now = [c[self.t - start] for start, c in self.chunks]
      w = np.exp(-self.m * np.arange(len(now)))
      action = (w / w.sum()) @ np.array(now)
    else:
      start, chunk = self.chunks[-1]
      action = chunk[self.t - start]
    self.t += 1
    return np.float32(action)
