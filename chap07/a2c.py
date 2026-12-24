"""
Advantage actor-critic (A2C) for discrete actions: several copies of
the environment, n-step returns and an entropy bonus.
"""
import keras
import numpy as np
import tensorflow as tf

from ac_utils import dense_network


def n_step_returns(rewards, next_values, terminated, ended, gamma):
  """Targets for V(s), for arrays of shape (steps, environments).
  The sum of rewards stops at the end of an episode or of the batch.
  Unless the last state is terminal, its value is added."""
  returns = np.zeros_like(rewards)
  last = len(rewards) - 1
  for t in reversed(range(len(rewards))):
    bootstrap = (1.0 - terminated[t]) * next_values[t]
    if t == last:
      future = bootstrap
    else:
      future = np.where(ended[t] > 0, bootstrap, returns[t + 1])
    returns[t] = rewards[t] + gamma * future
  return returns


class A2CAgent:
  def __init__(self, n_inputs, n_actions, hidden=(128, 128), lr=1e-3,
               lr_critic=5e-3, gamma=0.99, entropy_coeff=0.01,
               max_grad_norm=10.0, seed=0):
    self.gamma = gamma
    self.entropy_coeff = entropy_coeff
    self.max_grad_norm = max_grad_norm
    self.actor = dense_network(n_inputs, n_actions, hidden,
                               last_scale=0.01)
    self.critic = dense_network(n_inputs, 1, hidden)
    self.weights = (self.actor.trainable_variables
                    + self.critic.trainable_variables)
    self.lr, self.lr_critic = lr, lr_critic
    self.actor_optimizer = keras.optimizers.Adam(lr)
    self.critic_optimizer = keras.optimizers.Adam(lr_critic)
    self.rng = np.random.default_rng(seed)
    self.logits = tf.function(self.actor, jit_compile=True)
    self.v = tf.function(self.critic, jit_compile=True)

  def choose_actions(self, states):    # one action for each state
    logits = self.logits(states).numpy()
    noise = self.rng.gumbel(size=logits.shape)
    return np.argmax(logits + noise, axis=1)

  def greedy(self, state):
    return int(np.argmax(self.logits(state[None])[0]))

  @tf.function(jit_compile=True)
  def compute_gradients(self, s, a, returns):
    with tf.GradientTape() as tape:
      v = self.critic(s)[:, 0]
      # the actor must not change the critic
      advantages = tf.stop_gradient(returns - v)
      log_pi = tf.nn.log_softmax(self.actor(s))
      log_pi_a = tf.gather(log_pi, a, batch_dims=1)
      entropy = -tf.reduce_sum(tf.exp(log_pi) * log_pi, axis=1)
      loss = (-tf.reduce_mean(advantages * log_pi_a)
              - self.entropy_coeff * tf.reduce_mean(entropy)
              + tf.reduce_mean((returns - v)**2))
    grads = tape.gradient(loss, self.weights)
    return tf.clip_by_global_norm(grads, self.max_grad_norm)[0]

  @tf.function(jit_compile=True)
  def apply_gradients(self, grads):
    n = len(self.actor.trainable_variables)
    self.actor_optimizer.apply_gradients(
        zip(grads[:n], self.weights[:n]))
    self.critic_optimizer.apply_gradients(
        zip(grads[n:], self.weights[n:]))

  def set_learning_rates(self, fraction):
    self.actor_optimizer.learning_rate = self.lr * fraction
    self.critic_optimizer.learning_rate = self.lr_critic * fraction

  def gradients_from(self, batch):
    """The gradients for one batch collected by a Runner."""
    s, a, r, s_next, terminated, ended = batch
    n, m = r.shape                     # steps, environments
    v_next = self.v(s_next.reshape(n * m, -1)).numpy().reshape(n, m)
    returns = n_step_returns(r, v_next, terminated, ended, self.gamma)
    return self.compute_gradients(s.reshape(n * m, -1), a.reshape(-1),
                                  returns.reshape(-1))


class Runner:
  """Plays in several environments at the same time, and continues
  where it stopped each time collect() is called."""
  def __init__(self, envs, seed=0):
    self.envs = envs
    self.states = np.stack([env.reset(seed=seed + i)[0]
                            for i, env in enumerate(envs)])
    self.scores = np.zeros(len(envs))

  def collect(self, agent, n_steps):
    """Returns a batch of arrays of shape (n_steps, environments,
    ...), and (step in the batch, return) of the episodes that
    ended."""
    batch, finished = [], []
    for t in range(n_steps):
      actions = agent.choose_actions(self.states)
      next_states = np.zeros_like(self.states)
      rewards, terminated, ended = np.zeros((3, len(self.envs)),
                                            dtype=np.float32)
      states = self.states.copy()
      for i, env in enumerate(self.envs):
        next_states[i], rewards[i], terminated[i], truncated, _ = \
            env.step(int(actions[i]))
        ended[i] = terminated[i] or truncated
        self.scores[i] += rewards[i]
        self.states[i] = next_states[i]
        if ended[i]:                   # start the next episode
          finished.append((t + 1, float(self.scores[i])))
          self.states[i], _ = env.reset()
          self.scores[i] = 0.0
      batch.append((states, actions, rewards, next_states, terminated,
                    ended))
    return [np.stack(x) for x in zip(*batch)], finished


def train_a2c(envs, agent, n_steps, horizon=32, seed=0):
  """Train for n_steps environment steps, counted over all the
  environments. The learning rates fall linearly to 0. Returns the
  step at which each episode ended, and its return."""
  runner = Runner(envs, seed)
  end_steps, scores = [], []
  step = 0
  while step < n_steps:
    agent.set_learning_rates(1.0 - step / n_steps)
    batch, finished = runner.collect(agent, horizon)
    agent.apply_gradients(agent.gradients_from(batch))
    for t, score in finished:
      end_steps.append(step + t * len(envs))
      scores.append(score)
    step += horizon * len(envs)
  return end_steps, scores
