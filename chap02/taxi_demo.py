"""Taxi: a random policy compared with value iteration (Listings 2.5 and 2.6)."""
from dp_utils import make_env, run_episodes
from value_iteration import ValueIterationAgent

env = make_env("taxi")
print("Number of states:", env.observation_space.n)
print("Number of actions:", env.action_space.n)

print("--- Random policy")
env.action_space.seed(0)
results = run_episodes(env, lambda state: env.action_space.sample(),
                       n_episodes=1000, seed=0)
print(f"Mean return: {results['mean_return']:.1f}, "
      f"mean steps: {results['mean_steps']:.1f}, "
      f"stopped by the time limit: {results['truncated_rate']:.1%}")

print("--- Value iteration")
results = ValueIterationAgent(env).train_and_validate(n_episodes=1000, seed=0)
print(f"Mean return: {results['mean_return']:.2f}, "
      f"mean steps: {results['mean_steps']:.1f}, "
      f"success rate: {results['success_rate']:.3f}")
env.close()
