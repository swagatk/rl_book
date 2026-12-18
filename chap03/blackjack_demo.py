from mc_utils import make_env

env = make_env()
state, info = env.reset(seed=1)
print("State (player's sum, dealer's card, usable ace):", state)
print("Observation space:", env.observation_space)
print("Number of actions:", env.action_space.n, "(0 = stick, 1 = hit)")
next_state, reward, terminated, truncated, info = env.step(0)
print("After sticking: reward", reward, "terminated", terminated,
      "truncated", truncated)
env.close()
