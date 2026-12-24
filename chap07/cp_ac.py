import gymnasium as gym
import numpy as np
from ac_utils import evaluate, seed_everything
from actor_critic import ACAgent, train_actor_critic

seed_everything(0)
env = gym.make("CartPole-v1")
agent = ACAgent(n_inputs=4, n_actions=2)
end_steps, scores = train_actor_critic(env, agent, n_steps=100_000)
for block in np.array_split(scores, 5):
  print(f"{len(block)} episodes, mean return {np.mean(block):6.1f}")
result = evaluate(env, agent.greedy, n_episodes=100)
print(f"Greedy policy: mean return {result['mean_return']:.1f}")
