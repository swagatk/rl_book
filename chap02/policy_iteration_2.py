"""
Policy iteration that learns a stochastic policy pi(a|s), stored as a
table of action probabilities for each state.

Usage:
  python policy_iteration_2.py --env frozenlake
"""
import argparse

import numpy as np

from dp_utils import make_env, run_episodes, save_results


class PolicyIterationAgent2():
  def __init__(self, env, gamma=0.99, threshold=1e-10,
               max_iterations=10000):
    self.env = env
    # P[s][a]: list of (prob, next_state, reward, done) tuples
    self.P = env.unwrapped.P
    self.num_states = env.observation_space.n
    self.num_actions = env.action_space.n
    self.gamma = gamma
    self.threshold = threshold
    self.max_iterations = max_iterations

  def q_value(self, value_fn, state, action):
    q = 0.0
    for prob, next_state, reward, done in self.P[state][action]:
      # a terminal transition has no future value
      future = 0.0 if done else value_fn[next_state]
      q += prob * (reward + self.gamma * future)
    return q

  def policy_evaluation(self, policy):
    value_fn = np.zeros(self.num_states)
    while True:
      prev_value_fn = np.copy(value_fn)
      for state in range(self.num_states):
        # V(s) = sum_a pi(a|s) Q(s,a)
        value_fn[state] = sum(policy[state, action] *
                              self.q_value(prev_value_fn, state, action)
                              for action in range(self.num_actions))
      if np.max(np.fabs(prev_value_fn - value_fn)) < self.threshold:
        break
    return value_fn

  def policy_improvement(self, value_fn):
    improved_policy = np.zeros((self.num_states, self.num_actions))
    for state in range(self.num_states):
      q_values = np.array([self.q_value(value_fn, state, action)
                           for action in range(self.num_actions)])
      # share the probability equally between all best actions
      best_actions = np.flatnonzero(np.isclose(q_values, q_values.max()))
      improved_policy[state, best_actions] = 1.0 / len(best_actions)
    return improved_policy

  def policy_iteration(self):
    # start with equal probability for every action: pi(a|s) = 1/|A|
    policy = np.ones((self.num_states, self.num_actions))
    policy /= self.num_actions
    for i in range(self.max_iterations):
      value_fn = self.policy_evaluation(policy)
      improved_policy = self.policy_improvement(value_fn)
      if np.allclose(policy, improved_policy):
        print(f"Policy iteration converged after {i+1} iterations.")
        break
      policy = improved_policy
    return policy

  def train_and_validate(self, n_episodes=1000, seed=0):
    optimal_policy = self.policy_iteration()
    # act greedily: take the first of the most probable actions
    greedy = np.argmax(optimal_policy, axis=1)
    return run_episodes(self.env, lambda s: int(greedy[s]),
                        n_episodes, seed)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument("--env", choices=["frozenlake", "taxi"], default="frozenlake")
  parser.add_argument("--episodes", type=int, default=1000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", default=None, help="JSON file for the results")
  args = parser.parse_args()
  env = make_env(args.env)
  agent = PolicyIterationAgent2(env)
  results = agent.train_and_validate(args.episodes, args.seed)
  print(f"Mean return: {results['mean_return']:.3f}, "
        f"success rate: {results['success_rate']:.3f}, "
        f"mean steps: {results['mean_steps']:.1f} "
        f"({results['episodes']} episodes)")
  save_results(args.out, results, algorithm="policy_iteration_stochastic", **vars(args))
  env.close()
