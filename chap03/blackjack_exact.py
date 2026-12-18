"""
Exact values for Gymnasium's Blackjack-v1 (default rules), computed by
dynamic programming as in Chapter 2. The rules are known, so the model
is known: cards are drawn with replacement from
1, 2, ..., 9, 10, 10, 10, 10 (an infinite deck), the dealer draws until
the hand is worth 17 or more, and a natural 21 is treated like any
other 21 (natural=False, sab=False, as in mc_utils.make_env).
The Monte Carlo methods of Chapter 3 never use this model; these values
are only used to check them.

A state is the observation (player_sum, dealer_card, usable_ace).
Actions: 0 = stick, 1 = hit. Returns are undiscounted (gamma = 1).
"""
from functools import lru_cache

CARDS = [(c, (4 if c == 10 else 1) / 13) for c in range(1, 11)]
STICK, HIT = 0, 1


def hand_value(raw, ace):
  """Value of a hand whose cards (aces as 1) add up to raw."""
  return raw + 10 if ace and raw + 10 <= 21 else raw


def observation(raw, ace, dealer_card):
  usable = int(ace and raw + 10 <= 21)
  return (hand_value(raw, ace), dealer_card, usable)


@lru_cache(maxsize=None)
def dealer_outcomes(raw, ace):
  """Probabilities of the dealer's final score (0 if bust)."""
  value = hand_value(raw, ace)
  if value >= 17:
    return {value if value <= 21 else 0: 1.0}
  dist = {}
  for card, p in CARDS:
    for score, q in dealer_outcomes(raw + card, ace or card == 1).items():
      dist[score] = dist.get(score, 0.0) + p * q
  return dist


def stick_value(player_value, dealer_card):
  dist = dealer_outcomes(dealer_card, dealer_card == 1)
  return sum(q * ((player_value > s) - (player_value < s))
             for s, q in dist.items())


def evaluate(policy_probs):
  """Exact Q and V of a policy given as policy_probs(state) ->
  (p_stick, p_hit); policy_probs=None gives the optimal Q* and V*.
  Returns (Q, V, expected return from the start of an episode)."""
  Q, V = {}, {}

  @lru_cache(maxsize=None)
  def value(raw, ace, d):
    s = observation(raw, ace, d)
    q_hit = 0.0
    for card, p in CARDS:
      raw2, ace2 = raw + card, ace or card == 1
      bust = hand_value(raw2, ace2) > 21
      q_hit += p * (-1.0 if bust else value(raw2, ace2, d))
    q = (stick_value(s[0], d), q_hit)
    v = max(q) if policy_probs is None else \
        sum(p * x for p, x in zip(policy_probs(s), q))
    Q[s], V[s] = q, v
    return v

  start = 0.0
  for c1, p1 in CARDS:
    for c2, p2 in CARDS:
      for d, pd in CARDS:
        start += p1 * p2 * pd * value(c1 + c2, c1 == 1 or c2 == 1, d)
  return Q, V, start


def optimal_policy():
  Q, _, _ = evaluate(None)
  return {s: int(q[HIT] > q[STICK]) for s, q in Q.items()}
