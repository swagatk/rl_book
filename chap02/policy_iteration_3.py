"""
Policy iteration with the transition model stored as arrays, so that each
sweep is one matrix-vector product instead of Python loops:
  Q(s,a) = r(s,a) + gamma * sum_s' C(s,a,s') V(s')
where r(s,a) is the expected immediate reward and C(s,a,s') is the
probability of moving to s' without the episode ending.

Usage:
  python policy_iteration_3.py --env taxi
"""
import argparse

import numpy as np

from dp_utils import make_env, run_episodes, save_results


class PolicyIterationAgent3():
  def __init__(self, env, gamma=0.99, threshold=1e-10, max_iterations=10000, seed=0):
    self.env = env
    self.num_states = env.observation_space.n
    self.num_actions = env.action_space.n
    self.gamma = gamma
    self.threshold = threshold
    self.max_iterations = max_iterations
    self.rng = np.random.default_rng(seed)

  def model_arrays(self):
    r = np.zeros((self.num_states, self.num_actions))
    C = np.zeros((self.num_states, self.num_actions, self.num_states))
    P = self.env.unwrapped.P
    for state in range(self.num_states):
      for action in range(self.num_actions):
        for prob, next_state, reward, done in P[state][action]:
          r[state, action] += prob * reward
          if not done:       # a terminal transition has no future value
            C[state, action, next_state] += prob
    return r, C

  def q_values(self, value_fn, r, C):
    return r + self.gamma * C @ value_fn          # shape (states, actions)

  def policy_evaluation(self, policy, r, C):
    value_fn = np.zeros(self.num_states)
    states = np.arange(self.num_states)
    r_pi, C_pi = r[states, policy], C[states, policy]   # follow the policy
    while True:
      prev_value_fn = value_fn
      value_fn = r_pi + self.gamma * C_pi @ prev_value_fn
      if np.max(np.abs(prev_value_fn - value_fn)) < self.threshold:
        return value_fn

  def policy_iteration(self):
    r, C = self.model_arrays()
    policy = self.rng.integers(self.num_actions, size=self.num_states)  # random start
    for i in range(self.max_iterations):
      value_fn = self.policy_evaluation(policy, r, C)
      new_policy = np.argmax(self.q_values(value_fn, r, C), axis=1)
      if np.array_equal(policy, new_policy):
        print(f"Policy iteration converged after {i+1} iterations.")
        break
      policy = new_policy
    return policy

  def train_and_validate(self, n_episodes=1000, seed=0):
    optimal_policy = self.policy_iteration()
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
  agent = PolicyIterationAgent3(env, seed=args.seed)
  results = agent.train_and_validate(args.episodes, args.seed)
  print(f"Mean return: {results['mean_return']:.3f}, "
        f"success rate: {results['success_rate']:.3f}, "
        f"mean steps: {results['mean_steps']:.1f} "
        f"({results['episodes']} episodes)")
  save_results(args.out, results, algorithm="policy_iteration_vectorised", **vars(args))
  env.close()
