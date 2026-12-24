"""Settings of the Chapter 7 experiments, for each environment."""
ACTOR_CRITIC = {"CartPole-v1": dict(gamma=0.99),
                "LunarLander-v3": dict(gamma=0.995)}
A2C = {"CartPole-v1": dict(gamma=0.99),         # A3C uses the same
       "LunarLander-v3": dict(gamma=0.995)}
N_ENVS = 4       # environments (A2C) or workers (A3C)
HORIZON = 32     # steps in each environment for one update
