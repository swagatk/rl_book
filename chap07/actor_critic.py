"""
One-step actor-critic for discrete actions: both networks are updated
after every step, with the TD error.
"""
import keras
import numpy as np
import tensorflow as tf

from ac_utils import dense_network


class ACAgent:
  def __init__(self, n_inputs, n_actions, hidden=(128, 128), lr=1e-4,
               lr_critic=1e-3, gamma=0.99, seed=0):
    self.gamma = gamma
    # the actor outputs logits and the critic V(s), which can have any
    # sign, so neither has an activation function at the end
    self.actor = dense_network(n_inputs, n_actions, hidden,
                               last_scale=0.01)
    self.critic = dense_network(n_inputs, 1, hidden)
    self.actor_optimizer = keras.optimizers.Adam(lr)
    self.critic_optimizer = keras.optimizers.Adam(lr_critic)
    self.rng = np.random.default_rng(seed)
    self.logits = tf.function(self.actor, jit_compile=True)

  def choose_action(self, state):      # sample from pi(a|s)
    logits = self.logits(state[None])[0].numpy()
    return int(np.argmax(logits + self.rng.gumbel(size=len(logits))))

  def greedy(self, state):
    return int(np.argmax(self.logits(state[None])[0]))

  @tf.function(jit_compile=True)
  def update(self, s, a, r, s_next, terminated):
    # the target is computed outside the tapes: it is a constant
    v_next = self.critic(s_next[None])[0, 0]
    target = r + self.gamma * (1.0 - terminated) * v_next
    with tf.GradientTape() as tape:
      delta = target - self.critic(s[None])[0, 0]        # TD error
      critic_loss = delta**2
    weights = self.critic.trainable_variables
    self.critic_optimizer.apply_gradients(
        zip(tape.gradient(critic_loss, weights), weights))
    with tf.GradientTape() as tape:
      log_pi = tf.nn.log_softmax(self.actor(s[None]))[0]
      actor_loss = -delta * log_pi[a]     # delta is a constant here
    weights = self.actor.trainable_variables
    self.actor_optimizer.apply_gradients(
        zip(tape.gradient(actor_loss, weights), weights))


def train_actor_critic(env, agent, n_steps, seed=0):
  """Returns the step at which each episode ended, and its return."""
  end_steps, scores = [], []
  state, _ = env.reset(seed=seed)
  score = 0.0
  for step in range(1, n_steps + 1):
    action = agent.choose_action(state)
    next_state, reward, terminated, truncated, _ = env.step(action)
    agent.update(state, action, np.float32(reward), next_state,
                 np.float32(terminated))
    score += float(reward)
    state = next_state
    if terminated or truncated:
      end_steps.append(step)
      scores.append(score)
      state, _ = env.reset()
      score = 0.0
  return end_steps, scores
