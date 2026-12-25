"""
The Chapter 9 experiments. For each one: the methods, the number of
training steps or episodes, and the number of seeds.
"""
from dynaq import DynaQAgent, SamplingDynaQAgent

TABULAR = {
    # experiment -> (environment, options, episodes, agent settings, methods)
    "taxi": ("Taxi-v4", {}, 500,
             dict(alpha=0.1, gamma=0.99, epsilon=0.1, eps_min=0.1),
             {"Q-learning": (DynaQAgent, 0),
              "Dyna-Q, 5 planning updates": (DynaQAgent, 5),
              "Dyna-Q, 50 planning updates": (DynaQAgent, 50)}),
    "frozenlake": ("FrozenLake-v1", {"is_slippery": True}, 3000,
                   dict(alpha=0.05, gamma=0.99, epsilon=1.0, eps_min=0.1,
                        decay=0.998),
                   {"Q-learning": (DynaQAgent, 0),
                    "Dyna-Q, last outcome": (DynaQAgent, 10),
                    "Dyna-Q, all outcomes": (SamplingDynaQAgent, 10)})}

# method -> training steps
DEEP = {
    "pendulum": {"Planning, five networks": 2_000,
                 "Planning, one network": 2_000,
                 "Planning, true model": 0,
                 "SAC": 10_000},
    # the planner with other search settings (see SEARCH)
    "search": {"Planning, true model, 10 iterations": 0,
               "Planning, true model, 40 steps ahead": 0,
               "Planning, one network, 10 iterations": 2_000},
    "hidden": {"Dreamer, Gaussian": 10_000,
               "Dreamer, categorical": 10_000,
               "SAC": 10_000,
               "SAC, two observations": 10_000}}
SEARCH = {"10 iterations": dict(n_iterations=10),
          "40 steps ahead": dict(horizon=40)}
# Frozen Lake needs more seeds: its results differ most between them
SEEDS = {"taxi": 10, "frozenlake": 50, "pendulum": 5, "search": 5,
         "hidden": 5}
CATEGORICAL = dict(kl_scale=0.02)
