import numpy as np
from dreamer import DreamerAgent, train_dreamer
from mb_utils import evaluate_agent, make_env, seed_everything

seed_everything(0)
env = make_env("Pendulum-v1", hide_velocity=True)
agent = DreamerAgent(n_obs=2, n_actions=1)
end_steps, scores, losses = train_dreamer(env, agent, n_steps=10_000)
for i in range(0, 50, 10):
  print(f"episodes {i:2d}-{i + 9:2d}: "
        f"mean return {np.mean(scores[i:i + 10]):8.1f}")
result = evaluate_agent(env, agent, n_episodes=100)
print(f"Without exploration: mean return {result['mean_return']:.1f}")
