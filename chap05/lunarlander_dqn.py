"""
Double DQN on LunarLander-v3 (discrete actions), with uniform or
prioritised replay. Not used in the text; a further example.
Usage:  python lunarlander_dqn.py --steps 150000 [--per]
"""
import argparse

import gymnasium as gym
from dqn_utils import evaluate, seed_everything
from dqn import DQNAgent, DQNPERAgent, dense_q_network, train

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=150_000)
  parser.add_argument("--per", action="store_true")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  seed_everything(args.seed)
  env = gym.make("LunarLander-v3")
  Agent = DQNPERAgent if args.per else DQNAgent
  agent = Agent(dense_q_network((8,), 4, hidden=(256, 128)), lr=5e-4,
                buffer_size=50_000, train_every=4, target_every=1000,
                eps_steps=50_000, seed=args.seed)
  _, returns = train(env, agent, args.steps, seed=args.seed)
  print("mean of the last 50 training returns:",
        sum(returns[-50:]) / len(returns[-50:]))
  print("greedy policy, 50 episodes:",
        evaluate(env, agent.greedy, 50)["mean_return"])
