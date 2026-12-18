"""
First-visit and every-visit Monte Carlo prediction of the Q function
of a fixed policy on Blackjack.

Usage:  python mc_prediction.py
"""
from collections import defaultdict

import numpy as np

from mc_utils import compute_returns, generate_episode, make_env


def sample_policy_probs(state):
  """(p_stick, p_hit): mostly stick above 18, mostly hit otherwise."""
  player_sum, dealer_card, usable_ace = state
  return (0.8, 0.2) if player_sum > 18 else (0.2, 0.8)


def sample_policy(state, rng):
  p_stick, p_hit = sample_policy_probs(state)
  return 0 if rng.random() < p_stick else 1


def mc_predict(env, policy, n_episodes, gamma=1.0, first_visit=True,
               seed=0):
  """Estimate Q(s, a): the mean of the returns that follow (s, a)."""
  rng = np.random.default_rng(seed)
  n_actions = env.action_space.n
  N = defaultdict(lambda: np.zeros(n_actions))   # visit counts
  Q = defaultdict(lambda: np.zeros(n_actions))   # mean returns
  for i in range(n_episodes):
    episode = generate_episode(env, policy, rng, seed=seed + i)
    returns = compute_returns(episode, gamma)
    visited = set()
    for (s, a, r), G in zip(episode, returns):
      if first_visit and (s, a) in visited:
        continue                                 # not a first visit
      visited.add((s, a))
      N[s][a] += 1
      Q[s][a] += (G - Q[s][a]) / N[s][a]         # incremental mean
  return Q, N


def q_to_v(Q, policy_probs):
  """V(s) = sum over a of pi(a|s) Q(s, a)."""
  return {s: float(np.dot(policy_probs(s), q)) for s, q in Q.items()}


if __name__ == "__main__":
  from blackjack_exact import evaluate
  env = make_env()
  Q, N = mc_predict(env, sample_policy, n_episodes=500_000)
  V = q_to_v(Q, sample_policy_probs)
  _, V_exact, _ = evaluate(sample_policy_probs)  # check only
  print("States visited:", len(V))
  for s in [(21, 10, 0), (20, 5, 0), (13, 2, 1)]:
    print(f"V{s}: estimate {V[s]:+.3f}, exact {V_exact[s]:+.3f}, "
          f"visits {N[s].sum():.0f}")
  env.close()
