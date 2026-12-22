"""
DQN and Double DQN agents, with uniform (DQNAgent) or prioritised
(DQNPERAgent) experience replay, and the training loop used throughout
Chapter 5.
"""
import keras
import numpy as np
import tensorflow as tf

from buffer import PrioritisedReplayBuffer, ReplayBuffer, unpack


def dense_q_network(obs_shape, n_actions, hidden=(120, 84)):
  layers = [keras.layers.Input(shape=obs_shape)]
  layers += [keras.layers.Dense(n, activation="relu") for n in hidden]
  layers += [keras.layers.Dense(int(n_actions))]   # one Q per action
  return keras.Sequential(layers)


class DQNAgent:
  def __init__(self, model, double=True, lr=2.5e-4, gamma=0.99,
               eps_min=0.05, eps_steps=25_000, buffer_size=10_000,
               batch_size=128, train_start=1000, train_every=10,
               target_every=500, seed=0):
    self.model = model                              # Q(s, a; theta)
    self.target = keras.models.clone_model(model)   # Q(s, a; theta')
    self.target.set_weights(model.get_weights())
    self.n_actions = model.output_shape[-1]
    self.double, self.gamma = double, gamma
    self.eps_min, self.eps_steps = eps_min, eps_steps
    self.batch_size, self.train_start = batch_size, train_start
    self.train_every, self.target_every = train_every, target_every
    self.optimizer = keras.optimizers.Adam(lr, clipnorm=10.0)
    self.memory = ReplayBuffer(buffer_size, seed=seed)
    self.rng = np.random.default_rng(seed)
    self.steps = 0                      # environment steps so far
    # compiled with XLA: much faster, above all for single images
    self.q_values = tf.function(self.model, jit_compile=True)

  @property
  def epsilon(self):     # decays linearly from 1 to eps_min
    fraction = min(1.0, self.steps / self.eps_steps)
    return 1.0 + fraction * (self.eps_min - 1.0)

  def greedy(self, state):
    return int(np.argmax(self.q_values(state[None])[0]))

  def epsilon_greedy(self, state):
    if self.rng.random() < self.epsilon:
      return int(self.rng.integers(self.n_actions))
    return self.greedy(state)

  @tf.function(jit_compile=True)
  def gradient_step(self, s, a, r, s_next, terminated, weights):
    q_next = self.target(s_next)
    if self.double:      # the online network chooses the action
      best = tf.argmax(self.model(s_next), axis=1)
    else:                # the target network chooses the action
      best = tf.argmax(q_next, axis=1)
    future = tf.gather(q_next, best, batch_dims=1)
    y = r + self.gamma * (1.0 - terminated) * future
    with tf.GradientTape() as tape:
      q = tf.gather(self.model(s), a, batch_dims=1)
      loss = tf.reduce_mean(weights * (y - q)**2)
    grads = tape.gradient(loss, self.model.trainable_variables)
    self.optimizer.apply_gradients(
        zip(grads, self.model.trainable_variables))
    return y - q         # the TD errors

  def experience_replay(self):
    batch = unpack(self.memory.sample(self.batch_size))
    weights = np.ones(self.batch_size, dtype=np.float32)
    self.gradient_step(*batch, weights)

  def observe(self, s, a, r, s_next, terminated):
    """Store one transition, and train and update the target network
    when it is time to do so."""
    self.memory.add((s, a, r, s_next, terminated))
    self.steps += 1
    if self.steps >= self.train_start:
      if self.steps % self.train_every == 0:
        self.experience_replay()
      if self.steps % self.target_every == 0:
        self.target.set_weights(self.model.get_weights())


class DQNPERAgent(DQNAgent):
  def __init__(self, model, buffer_size=10_000, b_steps=5000,
               seed=0, **kwargs):
    super().__init__(model, buffer_size=1, seed=seed, **kwargs)
    self.memory = PrioritisedReplayBuffer(buffer_size,
                                          b_steps=b_steps, seed=seed)

  def experience_replay(self):
    indices, batch, weights = self.memory.sample(self.batch_size)
    td_errors = self.gradient_step(*unpack(batch), weights)
    self.memory.update_priorities(indices, td_errors.numpy())


def train(env, agent, n_steps, seed=0):
  """Train for n_steps environment steps. Returns the step at which each
  episode ended, and the return of each episode."""
  end_steps, returns = [], []
  state, _ = env.reset(seed=seed)
  score = 0.0
  for step in range(1, n_steps + 1):
    action = agent.epsilon_greedy(state)
    next_state, reward, terminated, truncated, info = env.step(action)
    agent.observe(state, action, reward, next_state, terminated)
    # a reward-shaping wrapper reports the original reward in info
    score += info.get("original_reward", reward)
    state = next_state
    if terminated or truncated:
      end_steps.append(step)
      returns.append(score)
      state, _ = env.reset()
      score = 0.0
  return end_steps, returns
