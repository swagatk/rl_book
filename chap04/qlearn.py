"""
Tabular Q-learning with an epsilon-greedy behaviour policy.
Usage:  python qlearn.py --env taxi
"""
import numpy as np


class QLearningAgent:
  def __init__(self, env, alpha=0.1, gamma=0.99, epsilon=1.0,
               eps_min=0.01, decay=0.999, seed=0):
    self.env = env
    self.alpha, self.gamma = alpha, gamma
    self.epsilon, self.eps_min, self.decay = epsilon, eps_min, decay
    self.seed = seed
    self.rng = np.random.default_rng(seed)
    self.n_actions = env.action_space.n
    self.Q = np.zeros((env.observation_space.n, self.n_actions))

  def epsilon_greedy(self, state):
    if self.rng.random() < self.epsilon:        # explore
      return int(self.rng.integers(self.n_actions))
    q = self.Q[state]                           # exploit, random tie-break
    return int(self.rng.choice(np.flatnonzero(q == q.max())))

  def greedy(self, state):
    return int(np.argmax(self.Q[state]))

  def update(self, s, a, r, s_next, terminated):
    # a terminal state has no future value; a truncated one does
    future = 0.0 if terminated else np.max(self.Q[s_next])
    td_error = r + self.gamma * future - self.Q[s, a]
    self.Q[s, a] += self.alpha * td_error

  def train(self, n_episodes):
    """Returns the return of every training episode."""
    returns = []
    state, _ = self.env.reset(seed=self.seed)
    for i in range(n_episodes):
      if i > 0:
        state, _ = self.env.reset()
      total = 0.0
      while True:
        action = self.epsilon_greedy(state)
        next_state, reward, terminated, truncated, _ = \
            self.env.step(action)
        self.update(state, action, reward, next_state, terminated)
        total += reward
        state = next_state
        if terminated or truncated:
          break
      returns.append(total)
      self.epsilon = max(self.epsilon * self.decay, self.eps_min)
    return returns


if __name__ == "__main__":
  import argparse
  from td_utils import make_env, run_episodes
  parser = argparse.ArgumentParser()
  parser.add_argument("--env", default="taxi", choices=["frozenlake", "taxi"])
  parser.add_argument("--episodes", type=int, default=20_000)
  args = parser.parse_args()
  env = make_env(args.env)
  agent = QLearningAgent(env)
  agent.train(args.episodes)
  print(run_episodes(env, agent.greedy, n_episodes=1000, seed=0))
