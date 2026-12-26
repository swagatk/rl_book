"""
The Chapter 11 experiments. All policies are trained with the same number
of updates and the same batch size on the same demonstrations.
"""
import diffusion  # noqa: F401  (finds the folder of Chapter 10)
from experts import LanderExpert, PickExpert
from obstacle import ObstacleExpert

FETCH = "FetchPickAndPlace-v4"
TASKS = {"obstacle": ("Obstacle", ObstacleExpert, {}),
         "scripted": (FETCH, PickExpert, {}),
         "hesitant": (FETCH, PickExpert, {"pauses": True}),
         "lander": ("LunarLander-v3", LanderExpert, {})}
N_DEMOS, N_UPDATES, BATCH, SEEDS = 50, 20_000, 64, 5
DDIM = [10, 5, 2]               # numbers of steps to compare
# policy -> kind of agent, options
POLICIES = {"Diffusion": ("diffusion", {}),
            "Diffusion, 2 states": ("diffusion", {"n_obs": 2}),
            "Diffusion, k=1": ("diffusion", {"chunk": 1}),
            "ACT": ("act", {}),
            "absolute error": ("act", {"cvae": False}),
            "squared error": ("squared", {})}
RUNS = ([(task, policy) for policy in ("Diffusion", "ACT")
         for task in TASKS]
        + [("obstacle", "absolute error"), ("obstacle", "squared error"),
           ("hesitant", "Diffusion, 2 states")]
        + [(task, "Diffusion, k=1")
           for task in ("scripted", "hesitant", "lander")])
# a smaller selection for a free Colab machine
QUICK = [("obstacle", "Diffusion"), ("obstacle", "squared error"),
         ("obstacle", "absolute error"), ("hesitant", "Diffusion")]
