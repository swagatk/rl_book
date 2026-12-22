"""
PPO on LunarLander-v3 with continuous actions.
Usage:  python lunarlander_ppo.py --steps 300000
"""
SETTINGS = dict(gamma=0.999, lam=0.98, lr=1e-3, epochs=4,
                entropy_coeff=0.01)
HORIZON = 4096            # steps collected for each policy update


if __name__ == "__main__":
  import argparse
  import gymnasium as gym
  import numpy as np
  from pg_utils import evaluate, seed_everything
  from ppo import PPOAgent, train_ppo
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=300_000)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  seed_everything(args.seed)
  env = gym.make("LunarLander-v3", continuous=True)
  agent = PPOAgent(n_states=8, high=env.action_space.high,
                   seed=args.seed, **SETTINGS)
  _, scores, _ = train_ppo(env, agent, args.steps, HORIZON, args.seed)
  for block in np.array_split(scores, 10):
    print(f"mean training return: {np.mean(block):7.1f}")
  print("greedy policy, 100 episodes:",
        evaluate(env, agent.greedy, 100)["mean_return"])
