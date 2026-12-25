"""
Soft actor-critic (SAC) for continuous actions, with two critics and a
temperature that is learned. All actions are between -1 and 1; use
make_env() of sac_utils.py for environments with other limits.
"""
import keras
import numpy as np
import tensorflow as tf

from sac_utils import Critic, ReplayBuffer, dense_network, unpack


class Actor(keras.Model):       # a = tanh(mu + sigma * eps)
  def __init__(self, n_states, n_actions, hidden=(128, 128)):
    super().__init__()
    self.net = dense_network(n_states, 2 * n_actions, hidden,
                             last_scale=0.01)

  def call(self, s, eps):
    """Return an action for each state and log pi(a|s)."""
    mu, log_std = tf.split(self.net(s), 2, axis=1)
    log_std = tf.clip_by_value(log_std, -20.0, 2.0)
    u = mu + tf.exp(log_std) * eps           # reparameterisation
    log_normal = -0.5 * (eps**2 + np.log(2 * np.pi)) - log_std
    # log(1 - tanh(u)^2), written so that it never becomes log(0)
    log_slope = 2.0 * (np.log(2.0) - u - tf.nn.softplus(-2.0 * u))
    return tf.tanh(u), tf.reduce_sum(log_normal - log_slope, axis=1)


class SACAgent:
  def __init__(self, n_states, n_actions, hidden=(128, 128),
               lr=1e-3, gamma=0.99, tau=0.005, batch_size=256,
               buffer_size=1_000_000, train_start=1000, seed=0):
    self.gamma, self.tau = gamma, tau
    self.n_actions, self.batch_size = n_actions, batch_size
    self.train_start = train_start
    self.target_entropy = -float(n_actions)
    self.rng = np.random.default_rng(seed)
    self.memory = ReplayBuffer(buffer_size, seed=seed)
    self.actor = Actor(n_states, n_actions, hidden)
    self.critics = [Critic(n_states, n_actions, hidden)
                    for _ in range(2)]
    self.log_alpha = tf.Variable(0.0)        # the temperature is 1
    s, a = tf.zeros((1, n_states)), tf.zeros((1, n_actions))
    for net, x in [(self.actor, (s, a)), (self.critics[0], (s, a)),
                   (self.critics[1], (s, a))]:
      net(*x)                   # the first call creates the weights
    self.create_targets(n_states, hidden)
    self.actor_optimizer, self.critic_optimizer, \
        self.alpha_optimizer = [keras.optimizers.Adam(lr)
                                for _ in range(3)]

  def create_targets(self, n_states, hidden):
    self.critic_targets = [Critic(n_states, self.n_actions, hidden)
                           for _ in range(2)]
    for net, target in zip(self.critics, self.critic_targets):
      target(tf.zeros((1, n_states)), tf.zeros((1, self.n_actions)))
      target.set_weights(net.get_weights())
    self.pairs = list(zip(self.critics, self.critic_targets))

  @tf.function(jit_compile=True)
  def act(self, s, eps):
    return self.actor(s, eps)[0]

  def greedy(self, state):      # no noise: a = tanh(mu)
    eps = np.zeros((1, self.n_actions), np.float32)
    return self.act(np.float32(state[None]), eps)[0].numpy()

  def explore(self, state):
    if len(self.memory) < self.train_start:  # random at first
      return self.rng.uniform(-1, 1, self.n_actions).astype(
          np.float32)
    return self.act(np.float32(state[None]), self.noise(1))[0].numpy()

  def noise(self, n):
    return self.rng.normal(size=(n, self.n_actions)).astype(
        np.float32)

  def observe(self, *transition):
    self.memory.add(transition)
    if len(self.memory) >= self.train_start:
      batch = unpack(self.memory.sample(self.batch_size))
      self.update(*[x.astype(np.float32) for x in batch],
                  self.noise(self.batch_size),
                  self.noise(self.batch_size))

  def soft_value(self, critics, s, a, log_pi):
    q = tf.minimum(critics[0](s, a), critics[1](s, a))
    return q - tf.exp(self.log_alpha) * log_pi

  def next_value(self, s_next, eps):
    a_next, log_pi = self.actor(s_next, eps)
    return self.soft_value(self.critic_targets, s_next, a_next,
                           log_pi)

  @tf.function(jit_compile=True)
  def update(self, s, a, r, s_next, terminated, eps, eps_next):
    # critics: both learn the same target
    y = r + self.gamma * (1.0 - terminated) * self.next_value(
        s_next, eps_next)
    with tf.GradientTape() as tape:
      loss = tf.add_n([tf.reduce_mean((y - critic(s, a))**2)
                       for critic in self.critics])
    weights = [w for c in self.critics for w in c.trainable_variables]
    self.critic_optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
    # actor: a high Q value and a high entropy
    with tf.GradientTape() as tape:
      a_new, log_pi = self.actor(s, eps)
      value = self.soft_value(self.critics, s, a_new, log_pi)
      loss = -tf.reduce_mean(value)
    weights = self.actor.trainable_variables
    self.actor_optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
    self.update_value(s, value)
    # temperature: rises while the entropy is below its target
    with tf.GradientTape() as tape:
      loss = -tf.exp(self.log_alpha) * tf.reduce_mean(
          log_pi + self.target_entropy)
    self.alpha_optimizer.apply_gradients(
        [(tape.gradient(loss, self.log_alpha), self.log_alpha)])
    # target networks: Polyak averaging
    for net, target in self.pairs:
      for w, w_target in zip(net.trainable_variables,
                             target.trainable_variables):
        w_target.assign(self.tau * w + (1.0 - self.tau) * w_target)

  def update_value(self, s, value):
    pass        # only used by the version with a value network


def train_sac(env, agent, n_steps, seed=0):
  end_steps, scores, alphas = [], [], []
  state, _ = env.reset(seed=seed)
  score = 0.0
  for step in range(1, n_steps + 1):
    action = agent.explore(state)
    next_state, reward, terminated, truncated, _ = env.step(action)
    agent.observe(state, action, float(reward), next_state,
                  terminated)
    state = next_state
    score += float(reward)
    if terminated or truncated:
      end_steps.append(step)
      scores.append(score)
      alphas.append(float(np.exp(agent.log_alpha.numpy())))
      state, _ = env.reset()
      score = 0.0
  return end_steps, scores, alphas
