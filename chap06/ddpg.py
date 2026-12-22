"""
Deep deterministic policy gradient (DDPG) for continuous actions.
"""
import keras
import numpy as np
import tensorflow as tf

from pg_utils import ReplayBuffer, dense_network, unpack


class OUActionNoise:
  """Ornstein-Uhlenbeck process: noise that is correlated in time."""
  def __init__(self, size, std=0.2, theta=0.15, dt=0.05, seed=None):
    self.size, self.std, self.theta, self.dt = size, std, theta, dt
    self.rng = np.random.default_rng(seed)
    self.reset()

  def reset(self):
    self.x = np.zeros(self.size)

  def __call__(self):
    self.x = (self.x - self.theta * self.x * self.dt
              + self.std * np.sqrt(self.dt)
              * self.rng.normal(size=self.size))
    return self.x


class Actor(keras.Model):       # a = mu(s; theta)
  def __init__(self, n_states, high, hidden=(256, 256)):
    super().__init__()
    self.net = dense_network(n_states, len(high), hidden,
                             last_scale=0.01)
    self.high = tf.constant(high, dtype=tf.float32)

  def call(self, s):            # tanh keeps actions within the limits
    return self.high * tf.tanh(self.net(s))


class Critic(keras.Model):      # Q(s, a; phi)
  def __init__(self, n_states, n_actions, hidden=(256, 256)):
    super().__init__()
    self.net = dense_network(n_states + n_actions, 1, hidden)

  def call(self, s, a):
    return self.net(tf.concat([s, a], axis=1))[:, 0]


class DDPGAgent:
  def __init__(self, n_states, high, lr_actor=1e-3, lr_critic=1e-3,
               gamma=0.99, tau=0.005, noise_std=0.2, batch_size=128,
               buffer_size=50_000, train_start=1000, seed=0):
    self.gamma, self.tau = gamma, tau
    self.high = np.asarray(high, dtype=np.float32)
    n_actions = len(self.high)
    self.actor, self.actor_target = [
        Actor(n_states, self.high) for _ in range(2)]
    self.critic, self.critic_target = [
        Critic(n_states, n_actions) for _ in range(2)]
    s, a = tf.zeros((1, n_states)), tf.zeros((1, n_actions))
    for net, target, x in [(self.actor, self.actor_target, (s,)),
                           (self.critic, self.critic_target, (s, a))]:
      net(*x), target(*x)       # the first call creates the weights
      target.set_weights(net.get_weights())
    self.actor_optimizer = keras.optimizers.Adam(lr_actor)
    self.critic_optimizer = keras.optimizers.Adam(lr_critic)
    self.noise = OUActionNoise(n_actions, noise_std, seed=seed)
    self.memory = ReplayBuffer(buffer_size, seed=seed)
    self.batch_size, self.train_start = batch_size, train_start
    self.mu = tf.function(self.actor, jit_compile=True)

  def greedy(self, state):
    return self.mu(state[None])[0].numpy()

  def explore(self, state):     # noise in units of the action limit
    a = self.greedy(state) + self.high * self.noise()
    return np.clip(a, -self.high, self.high).astype(np.float32)

  @tf.function(jit_compile=True)
  def update(self, s, a, r, s_next, terminated):
    # critic: the target action is chosen in the NEXT state
    a_next = self.actor_target(s_next)
    y = r + self.gamma * (1.0 - terminated) * self.critic_target(
        s_next, a_next)
    with tf.GradientTape() as tape:
      critic_loss = tf.reduce_mean((y - self.critic(s, a))**2)
    weights = self.critic.trainable_variables
    self.critic_optimizer.apply_gradients(
        zip(tape.gradient(critic_loss, weights), weights))
    # actor: gradient ascent on Q(s, mu(s))
    with tf.GradientTape() as tape:
      actor_loss = -tf.reduce_mean(self.critic(s, self.actor(s)))
    weights = self.actor.trainable_variables
    self.actor_optimizer.apply_gradients(
        zip(tape.gradient(actor_loss, weights), weights))
    # target networks: Polyak averaging
    for net, target in [(self.actor, self.actor_target),
                        (self.critic, self.critic_target)]:
      for w, w_target in zip(net.trainable_variables,
                             target.trainable_variables):
        w_target.assign(self.tau * w + (1.0 - self.tau) * w_target)

  def observe(self, *transition):
    self.memory.add(transition)
    if len(self.memory) >= self.train_start:
      self.update(*unpack(self.memory.sample(self.batch_size)))


def train_ddpg(env, agent, n_steps, seed=0):
  end_steps, scores = [], []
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
      state, _ = env.reset()
      agent.noise.reset()
      score = 0.0
  return end_steps, scores
