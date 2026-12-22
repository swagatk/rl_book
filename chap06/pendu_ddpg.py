import gymnasium as gym
import numpy as np
from ddpg import DDPGAgent, train_ddpg
from pg_utils import evaluate, seed_everything

seed_everything(0)
env = gym.make("Pendulum-v1")
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
agent = DDPGAgent(n_states=3, high=env.action_space.high)
end_steps, scores = train_ddpg(env, agent, n_steps=20_000)
for i in range(0, 100, 20):
  print(f"episodes {i:2d}-{i + 19:2d}: "
        f"mean return {np.mean(scores[i:i + 20]):8.1f}")
result = evaluate(env, agent.greedy, n_episodes=100)
print(f"Without exploration noise: mean return "
      f"{result['mean_return']:.1f}")
