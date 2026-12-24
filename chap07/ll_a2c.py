import gymnasium as gym
import numpy as np
from ac_utils import evaluate, seed_everything
from a2c import A2CAgent, train_a2c

seed_everything(0)
envs = [gym.make("LunarLander-v3") for _ in range(4)]
agent = A2CAgent(n_inputs=8, n_actions=4, gamma=0.995)
end_steps, scores = train_a2c(envs, agent, n_steps=500_000)
for block in np.array_split(scores, 5):
  print(f"{len(block)} episodes, mean return {np.mean(block):7.1f}")
result = evaluate(envs[0], agent.greedy, n_episodes=100)
print(f"Greedy policy: mean return {result['mean_return']:.1f}")
