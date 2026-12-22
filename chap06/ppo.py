"""
Proximal policy optimisation (PPO) for continuous actions, with the
clipped objective or the adaptive KL penalty.
"""
import keras
import numpy as np
import tensorflow as tf

from pg_utils import dense_network


class GaussianPolicy(keras.Model):
  """Normal distribution with independent components: the mean depends
  on the state, the standard deviation is a trained parameter."""
  def __init__(self, n_states, n_actions, hidden, log_std=0.0):
    super().__init__()
    self.net = dense_network(n_states, n_actions, hidden, "tanh",
                             last_scale=0.01)
    self.log_std = self.add_weight(
        shape=(n_actions,), name="log_std",
        initializer=keras.initializers.Constant(log_std))

  def call(self, s):
    mean = self.net(s)
    return mean, tf.zeros_like(mean) + self.log_std


def log_prob(a, mean, log_std):       # summed over action components
  z = (a - mean) / tf.exp(log_std)
  return -tf.reduce_sum(0.5 * z**2 + log_std
                        + 0.5 * np.log(2 * np.pi), axis=1)


def kl_divergence(mean0, log_std0, mean1, log_std1):  # KL(0 || 1)
  var0, var1 = tf.exp(2 * log_std0), tf.exp(2 * log_std1)
  return tf.reduce_sum(log_std1 - log_std0 - 0.5
                       + (var0 + (mean0 - mean1)**2) / (2 * var1),
                       axis=1)


def gae(rewards, values, next_values, terminated, ended, gamma, lam):
  """Generalised advantage estimates. A terminal state has no future
  value; a truncated episode keeps the value of its last state, but in
  both cases nothing is carried over from the next episode."""
  advantages = np.zeros_like(rewards)
  g = 0.0
  for t in reversed(range(len(rewards))):
    delta = (rewards[t] - values[t]
             + gamma * (1.0 - terminated[t]) * next_values[t])
    g = delta + gamma * lam * (1.0 - ended[t]) * g
    advantages[t] = g
  return advantages


class PPOAgent:
  def __init__(self, n_states, high, hidden=(64, 64), method="clip",
               lr=1e-3, gamma=0.99, lam=0.95, epsilon=0.2, beta=1.0,
               kl_target=0.01, entropy_coeff=0.0, epochs=10,
               batch_size=64, seed=0):
    self.high = np.asarray(high, dtype=np.float32)
    self.policy = GaussianPolicy(n_states, len(self.high), hidden)
    self.value = dense_network(n_states, 1, hidden, "tanh")
    self.policy(tf.zeros((1, n_states)))     # creates the weights
    self.policy_optimizer = keras.optimizers.Adam(lr, clipnorm=0.5)
    self.value_optimizer = keras.optimizers.Adam(lr, clipnorm=0.5)
    self.method = method                     # "clip" or "penalty"
    self.gamma, self.lam, self.epsilon = gamma, lam, epsilon
    self.beta, self.kl_target = beta, kl_target
    self.entropy_coeff = entropy_coeff
    self.epochs, self.batch_size = epochs, batch_size
    self.rng = np.random.default_rng(seed)
    self.pi = tf.function(self.policy, jit_compile=True)
    self.v = tf.function(self.value, jit_compile=True)

  def greedy(self, state):
    return np.clip(self.pi(state[None])[0][0], -self.high, self.high)

  def sample(self, state):
    mean, log_std = self.pi(state[None])
    noise = self.rng.normal(size=self.high.shape).astype(np.float32)
    return mean[0].numpy() + np.exp(log_std[0]) * noise

  @tf.function(jit_compile=True)
  def update_policy(self, s, a, adv, mean_old, log_std_old, beta):
    with tf.GradientTape() as tape:
      mean, log_std = self.policy(s)
      ratio = tf.exp(log_prob(a, mean, log_std)
                     - log_prob(a, mean_old, log_std_old))
      if self.method == "clip":
        clipped = tf.clip_by_value(ratio, 1.0 - self.epsilon,
                                   1.0 + self.epsilon)
        objective = tf.minimum(ratio * adv, clipped * adv)
      else:                                  # adaptive KL penalty
        kl = kl_divergence(mean_old, log_std_old, mean, log_std)
        objective = ratio * adv - beta * kl
      entropy = tf.reduce_sum(log_std, axis=1)   # up to a constant
      loss = -tf.reduce_mean(objective + self.entropy_coeff * entropy)
    weights = self.policy.trainable_variables    # includes log_std
    self.policy_optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))

  @tf.function(jit_compile=True)
  def update_value(self, s, targets):
    with tf.GradientTape() as tape:
      loss = tf.reduce_mean((targets - self.value(s)[:, 0])**2)
    weights = self.value.trainable_variables
    self.value_optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))

  def train(self, s, a, r, s_next, terminated, ended):
    """Update both networks with one batch of on-policy experience."""
    v, v_next = [self.v(x)[:, 0].numpy() for x in (s, s_next)]
    adv = gae(r, v, v_next, terminated, ended, self.gamma, self.lam)
    targets = adv + v                        # targets for V(s)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    mean_old, log_std_old = [x.numpy() for x in self.pi(s)]
    n, m = len(s), self.batch_size
    for _ in range(self.epochs):
      order = self.rng.permutation(n)
      for i in range(0, n - m + 1, m):
        j = order[i:i + m]
        self.update_policy(s[j], a[j], adv[j], mean_old[j],
                           log_std_old[j], np.float32(self.beta))
        self.update_value(s[j], targets[j])
    kl = float(np.mean(kl_divergence(mean_old, log_std_old,
                                     *self.pi(s))))
    if self.method == "penalty":             # adapt the coefficient
      if kl < self.kl_target / 1.5:
        self.beta /= 2.0
      elif kl > self.kl_target * 1.5:
        self.beta *= 2.0
    return kl


def train_ppo(env, agent, n_steps, horizon=2048, seed=0):
  """Alternate between collecting `horizon` steps with the current
  policy and training on them. Returns the step at which each episode
  ended, the return of each episode, and the KL divergence of each
  policy update."""
  end_steps, scores, kls = [], [], []
  state, _ = env.reset(seed=seed)
  score, step = 0.0, 0
  while step < n_steps:
    batch = []
    for _ in range(horizon):
      action = agent.sample(state)
      next_state, reward, terminated, truncated, _ = env.step(
          np.clip(action, -agent.high, agent.high))
      ended = terminated or truncated
      batch.append((state, action, reward, next_state, terminated,
                    ended))
      score += float(reward)
      step += 1
      state = next_state
      if ended:
        end_steps.append(step)
        scores.append(score)
        state, _ = env.reset()
        score = 0.0
    kls.append(agent.train(*[np.array(x, dtype=np.float32)
                             for x in zip(*batch)]))
  return end_steps, scores, kls
