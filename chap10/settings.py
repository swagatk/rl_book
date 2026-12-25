"""
The Chapter 10 experiments: kind of demonstrations -> environment, expert,
chunk sizes. Every policy is trained with each chunk size.
"""
from experts import LanderExpert, PickExpert

TASKS = {"lander": ("LunarLander-v3", LanderExpert, {}, [1, 5, 20]),
         "scripted": ("FetchPickAndPlace-v4", PickExpert, {},
                      [1, 10, 20, 40]),
         "hesitant": ("FetchPickAndPlace-v4", PickExpert,
                      {"pauses": True}, [1, 10, 20, 40])}
POLICIES = {"ACT": {}, "without CVAE": {"cvae": False}}
# only for the hesitant expert and a chunk size of 20
EXTRA = {"ACT, beta 1": {"beta": 1.0},
         "ACT, long": {}, "without CVAE, long": {"cvae": False}}
N_DEMOS, N_UPDATES, SEEDS = 50, 5000, 5


def n_updates(policy):
  """Four times as many for the policies that are trained for longer."""
  return N_UPDATES * (4 if "long" in policy else 1)


def runs():
  """All (task, policy, chunk size, options of the agent)."""
  result = [(task, policy, chunk, options)
            for task, (*_, chunks) in TASKS.items()
            for policy, options in POLICIES.items() for chunk in chunks]
  return result + [("hesitant", p, 20, o) for p, o in EXTRA.items()]
