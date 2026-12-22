"""
REINFORCE with a baseline on LunarLander-v3 (discrete actions).
Usage:  python lunarlander_reinforce.py --steps 500000
"""
import argparse

import gymnasium as gym
import numpy as np
from pg_utils import evaluate, seed_everything
from reinforce import REINFORCEAgent, train_reinforce

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=500_000)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  seed_everything(args.seed)
  env = gym.make("LunarLander-v3")
  agent = REINFORCEAgent(n_inputs=8, n_actions=4, baseline=True,
                         seed=args.seed)
  _, scores = train_reinforce(env, agent, args.steps, seed=args.seed)
  for block in np.array_split(scores, 10):
    print(f"mean training return: {np.mean(block):7.1f}")
  print("greedy policy, 100 episodes:",
        evaluate(env, agent.greedy, 100)["mean_return"])
