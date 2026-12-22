"""
REINFORCE (Monte Carlo policy gradient) for discrete actions, with an
optional learned baseline V(s).
"""
import keras
import numpy as np
import tensorflow as tf

from pg_utils import dense_network


def discounted_returns(rewards, gamma):
  """G_t = r_{t+1} + gamma * G_{t+1}, computed from the last step."""
  returns = np.zeros(len(rewards), dtype=np.float32)
  g = 0.0
  for t in reversed(range(len(rewards))):
    g = rewards[t] + gamma * g
    returns[t] = g
  return returns


class REINFORCEAgent:
  def __init__(self, n_inputs, n_actions, hidden=(128, 128), lr=1e-3,
               gamma=0.99, baseline=False, lr_baseline=1e-3, seed=0):
    self.gamma = gamma
    # the network outputs logits; softmax turns them into pi(a|s)
    self.policy = dense_network(n_inputs, n_actions, hidden,
                                last_scale=0.01)
    self.optimizer = keras.optimizers.Adam(lr)
    self.baseline = baseline
    if baseline:
      self.value = dense_network(n_inputs, 1, hidden)
      self.value_optimizer = keras.optimizers.Adam(lr_baseline)
    self.rng = np.random.default_rng(seed)
    self.logits = tf.function(self.policy, jit_compile=True)

  def choose_action(self, state):      # sample from pi(a|s)
    logits = self.logits(state[None])[0].numpy()
    # adding Gumbel noise and taking the maximum samples from softmax
    return int(np.argmax(logits + self.rng.gumbel(size=len(logits))))

  def greedy(self, state):
    return int(np.argmax(self.logits(state[None])[0]))

  @tf.function(reduce_retracing=True)
  def update(self, states, actions, returns):
    advantages = returns
    if self.baseline:
      with tf.GradientTape() as tape:
        v = self.value(states)[:, 0]
        value_loss = tf.reduce_mean((returns - v)**2)
      grads = tape.gradient(value_loss,
                            self.value.trainable_variables)
      self.value_optimizer.apply_gradients(
          zip(grads, self.value.trainable_variables))
      advantages = returns - v         # v from before the update
    with tf.GradientTape() as tape:
      log_pi = tf.nn.log_softmax(self.policy(states))
      log_pi_a = tf.gather(log_pi, actions, batch_dims=1)
      # minus sign: the optimiser minimises, we want gradient ascent
      loss = -tf.reduce_mean(advantages * log_pi_a)
    grads = tape.gradient(loss, self.policy.trainable_variables)
    self.optimizer.apply_gradients(
        zip(grads, self.policy.trainable_variables))

  def train(self, states, actions, rewards):    # one whole episode
    returns = discounted_returns(rewards, self.gamma)
    self.update(tf.constant(np.stack(states)), tf.constant(actions),
                tf.constant(returns))


def train_reinforce(env, agent, n_steps, seed=0):
  """Train on whole episodes until n_steps environment steps have
  been taken. Returns the step at which each episode ended, and its
  return."""
  end_steps, scores = [], []
  state, _ = env.reset(seed=seed)
  step = 0
  while step < n_steps:
    states, actions, rewards = [], [], []
    done = False
    while not done:
      action = agent.choose_action(state)
      states.append(state)
      actions.append(action)
      state, reward, terminated, truncated, _ = env.step(action)
      rewards.append(float(reward))
      done = terminated or truncated
    agent.train(states, actions, rewards)
    step += len(rewards)
    end_steps.append(step)
    scores.append(sum(rewards))
    state, _ = env.reset()
  return end_steps, scores
