"""
First-visit constant-alpha Monte Carlo control with an epsilon-greedy
policy whose epsilon decays after every episode, on Blackjack.

Usage:  python mc_control.py
"""
from collections import defaultdict

import numpy as np

from mc_utils import compute_returns, generate_episode, make_env


class MCControlAgent:
  def __init__(self, env, alpha=0.01, gamma=1.0, epsilon=1.0,
               eps_min=0.01, decay=0.9999, seed=0):
    self.env = env
    self.n_actions = env.action_space.n
    self.alpha, self.gamma = alpha, gamma
    self.epsilon, self.eps_min, self.decay = epsilon, eps_min, decay
    self.seed = seed
    self.rng = np.random.default_rng(seed)
    self.Q = defaultdict(lambda: np.zeros(self.n_actions))

  def epsilon_greedy(self, state, rng):
    if rng.random() < self.epsilon:              # explore
      return int(rng.integers(self.n_actions))
    q = self.Q[state]                            # exploit, random tie-break
    return int(rng.choice(np.flatnonzero(q == q.max())))

  def update_Q(self, episode):
    returns = compute_returns(episode, self.gamma)
    visited = set()
    for (s, a, r), G in zip(episode, returns):
      if (s, a) not in visited:                  # first visit only
        visited.add((s, a))
        self.Q[s][a] += self.alpha * (G - self.Q[s][a])

  def train(self, n_episodes=500_000):
    for i in range(n_episodes):
      episode = generate_episode(self.env, self.epsilon_greedy,
                                 self.rng, seed=self.seed + i)
      self.update_Q(episode)
      self.epsilon = max(self.epsilon * self.decay, self.eps_min)

  def greedy_policy(self):
    """Greedy action in every state visited during training."""
    return {s: int(np.argmax(q)) for s, q in self.Q.items()}


if __name__ == "__main__":
  from blackjack_exact import evaluate, optimal_policy
  env = make_env()
  agent = MCControlAgent(env)
  agent.train(n_episodes=500_000)
  policy = agent.greedy_policy()
  print("States visited:", len(policy))
  print(f"Final epsilon: {agent.epsilon:.4f}")
  # check against the exact solution (uses the rules, not experience)
  best = optimal_policy()
  hit = lambda s: (0.0, 1.0) if policy.get(s, 0) else (1.0, 0.0)
  print(f"Expected return of the learned policy: {evaluate(hit)[2]:.4f}")
  print(f"Expected return of the optimal policy: {evaluate(None)[2]:.4f}")
  print("States where the two policies differ:",
        sum(policy.get(s, 0) != a for s, a in best.items()))
  env.close()
