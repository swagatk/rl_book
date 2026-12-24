"""
SAC on LunarLander-v3 with continuous actions.
Usage:  python ll_sac.py --steps 200000
"""
import argparse

import numpy as np

from sac import SACAgent, train_sac
from sac_utils import evaluate, make_env, seed_everything
from settings import SETTINGS

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=200_000)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  seed_everything(args.seed)
  env = make_env("LunarLander-v3", continuous=True)
  agent = SACAgent(n_states=8, n_actions=2, seed=args.seed,
                   **SETTINGS["LunarLander-v3"])
  _, scores, _ = train_sac(env, agent, args.steps, args.seed)
  for block in np.array_split(scores, 10):
    print(f"{len(block)} episodes, mean training return {np.mean(block):7.1f}")
  print("greedy policy, 100 episodes:",
        evaluate(env, agent.greedy, 100)["mean_return"])
