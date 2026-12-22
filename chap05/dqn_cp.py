import gymnasium as gym
import numpy as np
from dqn_utils import evaluate, seed_everything
from dqn import DQNAgent, dense_q_network, train

seed_everything(0)
env = gym.make("CartPole-v1")
agent = DQNAgent(dense_q_network(obs_shape=(4,), n_actions=2), seed=0)
end_steps, returns = train(env, agent, n_steps=50_000)
for i in range(5):       # progress in blocks of 10,000 steps
  block = [r for t, r in zip(end_steps, returns)
           if i * 10_000 < t <= (i + 1) * 10_000]
  print(f"steps {i * 10_000:6d}-{(i + 1) * 10_000:6d}: "
        f"{len(block):4d} episodes, "
        f"mean return {np.mean(block):6.1f}")
result = evaluate(env, agent.greedy, n_episodes=100)
print(f"Greedy policy: mean return {result['mean_return']:.1f}")
