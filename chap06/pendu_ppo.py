import gymnasium as gym
import numpy as np
from pg_utils import evaluate, seed_everything
from ppo import PPOAgent, train_ppo

for method in ["clip", "penalty"]:
  seed_everything(0)
  env = gym.make("Pendulum-v1")
  agent = PPOAgent(n_states=3, high=env.action_space.high,
                   method=method, gamma=0.9)
  end_steps, scores, kls = train_ppo(env, agent, n_steps=100_000)
  print(f"--- PPO ({method})")
  for block in np.array_split(scores, 5):
    print(f"{len(block)} episodes, mean return {np.mean(block):8.1f}")
  result = evaluate(env, agent.greedy, n_episodes=100)
  print(f"Greedy policy: mean return {result['mean_return']:.1f}, "
        f"policy std {np.exp(agent.policy.log_std.numpy())[0]:.2f}")
