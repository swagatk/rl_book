"""
A small Dreamer: the actor and the critic learn only from sequences that
the world model imagines. For tasks without terminal states.
"""
import keras
import numpy as np
import tensorflow as tf

from mb_utils import dense_network
from rssm import Gaussian, WorldModel
from sac import Actor


class SequenceBuffer:
  """Time steps in the order in which they happened. Holds `size`
  steps, including one extra for the start of every episode."""
  def __init__(self, n_obs, n_actions, size=100_000, seed=0):
    self.data = [np.zeros((size, n), np.float32)
                 for n in (n_obs, n_actions, 1, 1)]
    self.n, self.rng = 0, np.random.default_rng(seed)

  def add(self, *step):         # obs, action before it, reward, first
    if self.n == len(self.data[0]):
      raise RuntimeError("the buffer is full: choose a larger size")
    for x, value in zip(self.data, step):
      x[self.n] = value
    self.n += 1

  def sample(self, batch, length):
    i = self.rng.integers(self.n - length + 1, size=batch)
    i = i[:, None] + np.arange(length)
    obs, action, reward, first = [x[i] for x in self.data]
    return obs, action, reward[..., 0], first[..., 0]


class DreamerAgent:
  def __init__(self, n_obs, n_actions, latent=None, hidden=(64, 64),
               batch=16, length=16, horizon=10, gamma=0.99, lam=0.95,
               lr_model=1e-3, lr_agent=3e-4, entropy=1e-3, tau=0.02,
               train_every=2, train_start=1000, seed=0, **model):
    self.n_actions, self.batch, self.length = n_actions, batch, length
    self.horizon, self.gamma, self.lam = horizon, gamma, lam
    self.entropy, self.tau = entropy, tau
    self.train_every, self.train_start = train_every, train_start
    self.latent = latent or Gaussian()
    self.rng = np.random.default_rng(seed)
    self.memory = SequenceBuffer(n_obs, n_actions, seed=seed)
    self.world = WorldModel(n_obs, n_actions, self.latent, **model)
    n_x = self.world.n_h + self.latent.size    # the input is (h, z)
    self.actor = Actor(n_x, n_actions, hidden)     # from Chapter 8
    self.critic, self.critic_target = [
        dense_network(n_x, 1, hidden, "swish") for _ in range(2)]
    self.critic_target.set_weights(self.critic.get_weights())
    self.optimizers = [
        keras.optimizers.Adam(lr, global_clipnorm=100.0)
        for lr in (lr_model, lr_agent, lr_agent)]
    self.reset()

  def reset(self):              # at the start of every episode
    self.state = self.world.start(1)
    self.last_action = np.zeros((1, self.n_actions), np.float32)

  @tf.function(jit_compile=True)
  def step(self, state, last_action, obs, eps_z, eps_a):
    state, _ = self.world.observe(state, last_action, obs, eps_z)
    return state, self.actor(tf.concat(state, axis=1), eps_a)[0]

  def act(self, obs, explore=False):
    """Update the latent state with obs, then choose an action."""
    eps = self.rng.normal(size=(1, self.n_actions)) * explore
    self.state, action = self.step(
        self.state, self.last_action, np.float32(obs[None]),
        self.latent.noise(self.rng, 1), np.float32(eps))
    self.last_action = action.numpy()
    return self.last_action[0]

  def learn(self):
    b, n, h = self.batch, self.batch * self.length, self.horizon
    return self.update(
        *self.memory.sample(b, self.length),
        self.latent.noise(self.rng, b, self.length),
        self.latent.noise(self.rng, h, n),
        np.float32(self.rng.normal(size=(h, n, self.n_actions))))

  def apply(self, optimizer, tape, loss, net):
    weights = net.trainable_variables
    optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))

  @tf.function(jit_compile=True)
  def update(self, obs, action, reward, first, eps_post, eps_prior,
             eps_action):
    # 1. the world model learns from real sequences
    with tf.GradientTape() as tape:
      loss, state, parts = self.world.sequence_loss(
          obs, action, reward, first, eps_post)
    self.apply(self.optimizers[0], tape, loss, self.world)
    # 2. the actor learns in imagination, from every real state
    state = [tf.stop_gradient(x) for x in state]
    with tf.GradientTape() as tape:
      x = tf.concat(state, axis=1)
      xs, rewards, values, log_pis = [x], [], [], []
      for t in range(self.horizon):
        a, log_pi = self.actor(tf.stop_gradient(x), eps_action[t])
        state = self.world.imagine(state, a, eps_prior[t])
        x = tf.concat(state, axis=1)
        xs.append(x)
        rewards.append(self.world.reward(x)[:, 0])
        values.append(self.critic_target(x)[:, 0])
        log_pis.append(log_pi)
      returns = self.lambda_returns(rewards, values)
      loss = tf.reduce_mean(
          self.entropy * tf.stack(log_pis) - returns)
    self.apply(self.optimizers[1], tape, loss, self.actor)
    # 3. the critic learns the returns of the imagined states
    x = tf.stop_gradient(tf.concat(xs[:-1], axis=0))
    y = tf.reshape(tf.stop_gradient(returns), [-1])
    with tf.GradientTape() as tape:
      loss = tf.reduce_mean((self.critic(x)[:, 0] - y)**2)
    self.apply(self.optimizers[2], tape, loss, self.critic)
    for w, w_target in zip(self.critic.trainable_variables,
                           self.critic_target.trainable_variables):
      w_target.assign(self.tau * w + (1.0 - self.tau) * w_target)
    return parts

  def lambda_returns(self, rewards, values):
    """values[t] belongs to the state reached with rewards[t]."""
    result, g = [], values[-1]
    for r, v in zip(reversed(rewards), reversed(values)):
      g = r + self.gamma * ((1.0 - self.lam) * v + self.lam * g)
      result.append(g)
    return tf.stack(result[::-1])


def train_dreamer(env, agent, n_steps, seed=0, reward_scale=0.1):
  scores, end_steps, losses, score = [], [], [], 0.0
  obs, _ = env.reset(seed=seed)
  agent.reset()
  agent.memory.add(obs, 0.0, 0.0, 1.0)
  for step in range(1, n_steps + 1):
    action = agent.act(obs, explore=True)
    if step <= agent.train_start:              # random at first
      action = agent.rng.uniform(-1, 1, agent.n_actions).astype(
          np.float32)
      agent.last_action = action[None]
    obs, reward, terminated, truncated, _ = env.step(action)
    assert not terminated, "terminal states are not modelled"
    agent.memory.add(obs, action, reward_scale * reward, 0.0)
    score += float(reward)
    if truncated:
      scores.append(score)
      end_steps.append(step)
      obs, _ = env.reset()
      agent.reset()
      agent.memory.add(obs, 0.0, 0.0, 1.0)
      score = 0.0
    if step >= agent.train_start and step % agent.train_every == 0:
      losses.append([float(x) for x in agent.learn()])
  return end_steps, scores, losses
