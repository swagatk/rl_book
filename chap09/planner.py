"""
Model predictive control: plan a sequence of actions with the learned
model and the cross-entropy method (CEM), take the first action, and
plan again in the next step.
"""
import numpy as np
import tensorflow as tf

from dynamics import EnsembleModel


class PlanningAgent:
  def __init__(self, n_states, n_actions, horizon=20, n_samples=100,
               n_elites=10, n_iterations=3, n_models=5,
               updates_per_episode=1000, seed=0):
    self.n_actions, self.horizon = n_actions, horizon
    self.n_elites = n_elites
    self.noise_shape = (n_iterations, n_samples, horizon, n_actions)
    self.updates_per_episode = updates_per_episode
    self.rng = np.random.default_rng(seed)
    self.model = EnsembleModel(n_states, n_actions, n_models,
                               seed=seed)
    self.reset()

  def reset(self):              # at the start of every episode
    self.mean = np.zeros((self.horizon, self.n_actions), np.float32)

  def returns(self, s, actions):
    """Predicted return of each sequence: mean over the networks."""
    total = 0.0
    for k in range(self.model.n_models):
      s_k = tf.repeat(s[None], len(actions), axis=0)
      for t in range(self.horizon):
        s_k, r = self.model.predict(k, s_k, actions[:, t])
        total += r
    return total / self.model.n_models

  @tf.function(jit_compile=True)
  def plan(self, s, mean, noise):
    std = tf.ones_like(mean)
    for eps in tf.unstack(noise):              # one iteration of CEM
      actions = tf.clip_by_value(mean + std * eps, -1.0, 1.0)
      best = tf.math.top_k(self.returns(s, actions),
                           self.n_elites).indices
      elites = tf.gather(actions, best)
      mean = tf.reduce_mean(elites, axis=0)
      std = tf.math.reduce_std(elites, axis=0)
    return mean

  def act(self, state):
    noise = self.rng.normal(size=self.noise_shape).astype(np.float32)
    plan = self.plan(np.float32(state), self.mean, noise).numpy()
    # the rest of the plan is the first guess in the next step
    self.mean = np.append(plan[1:], np.zeros_like(plan[:1]), axis=0)
    return plan[0]


def train_planner(env, agent, n_episodes, seed=0,
                  after_episode=lambda i: None):
  """The first episode is random. The model learns after each episode
  from all transitions so far."""
  data, scores, end_steps = [], [], []
  for i in range(n_episodes):
    state, _ = env.reset(seed=seed if i == 0 else None)
    agent.reset()
    score, done = 0.0, False
    while not done:
      action = agent.act(state) if i > 0 else agent.rng.uniform(
          -1, 1, agent.n_actions).astype(np.float32)
      next_state, reward, terminated, truncated, _ = env.step(action)
      assert not terminated, "terminal states are not modelled"
      data.append((state, action, reward, next_state))
      score += float(reward)
      state, done = next_state, truncated
    scores.append(score)
    end_steps.append(len(data))
    s, a, r, s_next = [np.array(x) for x in zip(*data)]
    agent.model.fit(s, a, r, s_next, agent.updates_per_episode)
    after_episode(i)
  return end_steps, scores
