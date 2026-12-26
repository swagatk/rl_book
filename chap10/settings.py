"""
The Chapter 10 experiments: kind of demonstrations -> environment, expert,
chunk sizes. Every policy is trained with each chunk size.
"""
from experts import LanderExpert, MemorylessExpert, PickExpert

TASKS = {"lander": ("LunarLander-v3", LanderExpert, {}, [1, 5, 20]),
         "scripted": ("FetchPickAndPlace-v4", PickExpert, {},
                      [1, 10, 20, 40]),
         "hesitant": ("FetchPickAndPlace-v4", PickExpert,
                      {"pauses": True}, [1, 10, 20, 40]),
         "memoryless": ("FetchPickAndPlace-v4", MemorylessExpert, {}, [])}
POLICIES = {"ACT": {}, "without CVAE": {"cvae": False}}
# further checks: task, policy, chunk size, options
EXTRA = [("hesitant", "ACT, beta 1", 20, {"beta": 1.0}),
         ("hesitant", "ACT, long", 20, {}),
         ("hesitant", "without CVAE, long", 20, {"cvae": False}),
         ("lander", "ACT, beta 1", 1, {"beta": 1.0}),
         ("scripted", "without CVAE, long", 1, {"cvae": False}),
         ("memoryless", "without CVAE", 1, {"cvae": False}),
         ("memoryless", "without CVAE, long", 1, {"cvae": False})]
N_DEMOS, N_UPDATES, SEEDS = 50, 5000, 5


def n_updates(policy):
  """Four times as many for the policies that are trained for longer."""
  return N_UPDATES * (4 if "long" in policy else 1)


def runs():
  """All (task, policy, chunk size, options of the agent)."""
  result = [(task, policy, chunk, options)
            for task, (*_, chunks) in TASKS.items()
            for policy, options in POLICIES.items() for chunk in chunks]
  return result + EXTRA
