import gymnasium as gym
import numpy as np
from pg_utils import evaluate, seed_everything
from reinforce import REINFORCEAgent, train_reinforce

for baseline in [False, True]:
  seed_everything(0)
  env = gym.make("CartPole-v1")
  agent = REINFORCEAgent(n_inputs=4, n_actions=2, baseline=baseline)
  end_steps, scores = train_reinforce(env, agent, n_steps=100_000)
  print("--- REINFORCE" + (" with baseline" if baseline else ""))
  for block in np.array_split(scores, 5):
    print(f"{len(block)} episodes, mean return {np.mean(block):6.1f}")
  result = evaluate(env, agent.greedy, n_episodes=100)
  print(f"Greedy policy: mean return {result['mean_return']:.1f}")
