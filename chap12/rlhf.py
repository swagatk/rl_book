"""
Reinforcement learning from human feedback in three stages: clone
demonstrations, learn a reward from preferences, and improve the
policy with PPO and a KL penalty. DPO replaces the last two stages.
"""
import keras
import numpy as np
import tensorflow as tf

from balance import T, rollout
from pg_utils import dense_network


def log_probs(net, states, actions):
  """log pi(a | s) for every step of every episode, shape (n, T)."""
  shape = tf.shape(actions)
  logits = net(tf.reshape(states, (-1, states.shape[-1])))
  logp = tf.nn.log_softmax(logits)
  logp = tf.gather(logp, tf.reshape(actions, (-1,)), batch_dims=1)
  return tf.reshape(logp, shape)


class Policy:
  """A network with the logits of the two actions."""
  def __init__(self, seed=0, hidden=(64, 64)):
    self.net = dense_network(4, 2, hidden, "tanh", last_scale=0.01)
    self.rng = np.random.default_rng(seed)
    self.logits = tf.function(self.net, jit_compile=True)

  def copy(self, seed=0):
    new = Policy(seed)
    new.net.set_weights(self.net.get_weights())
    return new

  def act(self, states):
    logits = self.logits(np.float32(states)).numpy()
    p = 1 / (1 + np.exp(logits[:, 0] - logits[:, 1]))
    return (self.rng.random(len(p)) < p).astype(np.int32)


def minibatches(rng, n, size, n_updates):
  for _ in range(n_updates):
    yield rng.choice(n, size, replace=False)


def clone(policy, states, actions, alive, n_updates=2000, lr=1e-3,
          seed=0):
  """Stage 1: maximise the likelihood of the demonstrated actions."""
  keep = alive > 0
  s, a = states[:, :-1][keep], actions[keep]
  optimizer = keras.optimizers.Adam(lr)
  weights = policy.net.trainable_variables

  @tf.function(jit_compile=True)
  def update(s, a):
    with tf.GradientTape() as tape:
      loss = -tf.reduce_mean(log_probs(policy.net, s[:, None],
                                       a[:, None]))
    optimizer.apply(tape.gradient(loss, weights), weights)
    return loss
  return np.array([update(s[i], a[i]) for i in minibatches(
      np.random.default_rng(seed), len(s), 256, n_updates)])


def preference_loss(difference):
  """-log sigmoid(difference), for the reward of the preferred episode
  minus the reward of the other one."""
  return tf.reduce_mean(tf.nn.softplus(-difference))


class RewardModel:
  """Stage 2: a reward for every step. Its sum over an episode
  explains which of two episodes the human prefers."""
  def __init__(self, hidden=(64, 64)):
    self.net = dense_network(4, 1, hidden, "tanh")
    self.score = tf.function(self.rewards, jit_compile=True)

  def rewards(self, states):    # shape (n, T): one for each new state
    s = states[:, 1:]
    r = self.net(tf.reshape(s, (-1, s.shape[-1])))
    return tf.reshape(r, tf.shape(s)[:2])

  def fit(self, winners, losers, n_updates=2000, batch=32, lr=1e-3,
          seed=0):
    optimizer = keras.optimizers.Adam(lr)
    weights = self.net.trainable_variables

    @tf.function(jit_compile=True)
    def update(winners, losers):
      with tf.GradientTape() as tape:
        difference = tf.reduce_sum(self.rewards(winners)
                                   - self.rewards(losers), axis=1)
        loss = preference_loss(difference)
      optimizer.apply(tape.gradient(loss, weights), weights)
      return loss
    rng = np.random.default_rng(seed)
    batches = minibatches(rng, len(winners), batch, n_updates)
    return np.array([update(winners[i], losers[i]) for i in batches])


def advantages(rewards, values, gamma=0.99, lam=0.95):
  """GAE (Chapter 6). The critic does not know the time, so step T is
  treated like any other step, and not as the end of the task."""
  adv, g = np.zeros_like(rewards), 0.0
  for t in reversed(range(rewards.shape[1])):
    delta = rewards[:, t] + gamma * values[:, t + 1] - values[:, t]
    g = delta + gamma * lam * g
    adv[:, t] = g
  return adv


def ppo(policy, reference, reward, beta, n_iterations=100,
        n_episodes=32, epochs=5, batch=512, lr=3e-4, critic_lr=3e-3,
        epsilon=0.2, gamma=0.99, seed=0, log=None):
  """Stage 3: PPO with the reward r - beta log(pi / pi_ref)."""
  rng = np.random.default_rng(seed)
  critic = dense_network(4, 1, (64, 64), "tanh")
  value = tf.function(critic, jit_compile=True)
  logp = tf.function(log_probs, jit_compile=True)
  n_updates = n_iterations * epochs * (n_episodes * T // batch)
  update = ppo_update(policy.net, critic, lr, critic_lr, epsilon,
                      n_updates)
  for iteration in range(n_iterations):
    states, actions, up = rollout(
        policy.act, rng.integers(10**6, 2 * 10**6, n_episodes))
    old = logp(policy.net, states[:, :-1], actions).numpy()
    ref = logp(reference.net, states[:, :-1], actions).numpy()
    log_ratio = up * (old - ref)
    r = np.array(reward(states))
    if log:
      log(states, r, log_ratio)
    if iteration == 0:
      mean, scale = r.mean(), (1 - gamma) / r.std()
    # with this mean and scale, the values are not far from 0 and 1
    r = scale * (r - mean - beta * log_ratio)
    v = value(states.reshape(-1, 4)).numpy().reshape(n_episodes, -1)
    adv = advantages(r, v, gamma)
    targets = adv + v[:, :-1]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    data = [states[:, :-1].reshape(-1, 4)] + [
        x.reshape(-1) for x in (actions, old, adv, targets, up)]
    for _ in range(epochs):
      order = rng.permutation(len(data[1]))
      for i in range(0, len(order) - batch + 1, batch):
        update(*[x[order[i:i + batch]] for x in data])
  return policy


def ppo_update(actor, critic, lr, critic_lr, epsilon, n_updates):
  """One step of PPO with the clipped objective (Chapter 6). The
  learning rate of the policy falls to zero."""
  lr = keras.optimizers.schedules.PolynomialDecay(lr, n_updates, 0.0)
  optimizers = [keras.optimizers.Adam(x) for x in (lr, critic_lr)]

  @tf.function(jit_compile=True)
  def update(s, a, old, adv, targets, up):
    with tf.GradientTape(persistent=True) as tape:
      logp = log_probs(actor, s[:, None], a[:, None])[:, 0]
      ratio = tf.exp(logp - old)
      clipped = tf.clip_by_value(ratio, 1 - epsilon, 1 + epsilon)
      # after a fall (up = 0), the actions have no effect
      gain = tf.minimum(ratio * adv, clipped * adv)
      loss = -tf.reduce_mean(up * gain)
      error = tf.reduce_mean((critic(s)[:, 0] - targets)**2)
    for optimizer, net, x in zip(optimizers, (actor, critic),
                                 (loss, error)):
      weights = net.trainable_variables
      optimizer.apply(tape.gradient(x, weights), weights)
  return update


def dpo_loss(net, ref_net, winners, losers, beta):
  """winners and losers: states, actions and up of the episodes."""
  def log_ratio(states, actions, up):
    s = states[:, :-1]          # there is no action in the last state
    d = log_probs(net, s, actions) - log_probs(ref_net, s, actions)
    return tf.reduce_sum(up * d, axis=1)
  return preference_loss(beta * (log_ratio(*winners)
                                 - log_ratio(*losers)))


def dpo(policy, reference, winners, losers, beta, n_updates=2000,
        batch=32, lr=3e-4, seed=0):
  """Improves the policy with the preferences, without a reward."""
  optimizer = keras.optimizers.Adam(lr)
  weights = policy.net.trainable_variables

  @tf.function(jit_compile=True)
  def update(winners, losers):
    with tf.GradientTape() as tape:
      loss = dpo_loss(policy.net, reference.net, winners, losers,
                      beta)
    optimizer.apply(tape.gradient(loss, weights), weights)
    return loss
  rng = np.random.default_rng(seed)
  batches = minibatches(rng, len(winners[0]), batch, n_updates)
  return np.array([update([x[i] for x in winners],
                          [x[i] for x in losers]) for i in batches])
