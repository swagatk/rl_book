"""Solve Frozen Lake with value iteration and policy iteration (Listing 2.4)."""
from dp_utils import make_env
from policy_iteration_1 import PolicyIterationAgent
from value_iteration import ValueIterationAgent

env = make_env("frozenlake")   # 4x4 map, slippery ice
print("Number of states:", env.observation_space.n)
print("Number of actions:", env.action_space.n)
for name, Agent in [("Value iteration", ValueIterationAgent),
                    ("Policy iteration", PolicyIterationAgent)]:
  print(f"--- {name}")
  results = Agent(env).train_and_validate(n_episodes=1000, seed=0)
  print(f"Success rate: {results['success_rate']:.3f}, "
        f"mean steps: {results['mean_steps']:.1f}")
env.close()
