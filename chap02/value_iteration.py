"""
Value iteration for environments with a known transition model
(Gymnasium's toy-text environments expose it as env.unwrapped.P).

Usage:
  python value_iteration.py --env frozenlake
  python value_iteration.py --env taxi --out results/taxi_vi.json
"""
import argparse

import numpy as np

from dp_utils import make_env, run_episodes, save_results


class ValueIterationAgent():
  def __init__(self, env, gamma=0.99, threshold=1e-10, max_iterations=10000):
    self.env = env
    self.P = env.unwrapped.P        # P[s][a] = [(prob, next_state, reward, done), ...]
    self.num_states = env.observation_space.n
    self.num_actions = env.action_space.n
    self.gamma = gamma
    self.threshold = threshold
    self.max_iterations = max_iterations

  def q_value(self, value_table, state, action):
    # Bellman backup; a terminal transition has no future value
    return np.sum([trans_prob *
                   (reward + self.gamma * value_table[next_state] * (not done))
                   for trans_prob, next_state, reward, done in self.P[state][action]])

  def value_iteration(self):
    value_table = np.zeros(self.num_states)
    for i in range(self.max_iterations):
      prev_value_table = np.copy(value_table)
      for state in range(self.num_states):
        value_table[state] = max(self.q_value(prev_value_table, state, action)
                                 for action in range(self.num_actions))
      if np.max(np.fabs(prev_value_table - value_table)) < self.threshold:
        print(f"Value iteration converged after {i+1} iterations.")
        break
    return value_table

  def extract_policy(self, value_table):
    policy = np.zeros(self.num_states, dtype=int)
    for state in range(self.num_states):
      q_values = [self.q_value(value_table, state, action)
                  for action in range(self.num_actions)]
      policy[state] = np.argmax(q_values)
    return policy

  def train_and_validate(self, n_episodes=1000, seed=0):
    optimal_value = self.value_iteration()
    optimal_policy = self.extract_policy(optimal_value)
    return run_episodes(self.env, lambda s: int(optimal_policy[s]),
                        n_episodes, seed)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument("--env", choices=["frozenlake", "taxi"], default="frozenlake")
  parser.add_argument("--episodes", type=int, default=1000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", default=None, help="JSON file for the results")
  args = parser.parse_args()
  env = make_env(args.env)
  agent = ValueIterationAgent(env)
  results = agent.train_and_validate(args.episodes, args.seed)
  print(f"Mean return: {results['mean_return']:.3f}, "
        f"success rate: {results['success_rate']:.3f}, "
        f"mean steps: {results['mean_steps']:.1f} "
        f"({results['episodes']} episodes)")
  save_results(args.out, results, algorithm="value_iteration", **vars(args))
  env.close()
