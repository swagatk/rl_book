import numpy as np
from sac import SACAgent, train_sac
from sac_utils import evaluate, make_env, seed_everything

seed_everything(0)
env = make_env("FetchReachDense-v4")
n_states = env.observation_space.shape[0]
print("State:", n_states, "numbers; action:", env.action_space)
agent = SACAgent(n_states, n_actions=4)
end_steps, scores, alphas = train_sac(env, agent, n_steps=20_000)
for i in range(0, 400, 80):
  print(f"episodes {i:3d}-{i + 79:3d}: "
        f"mean return {np.mean(scores[i:i + 80]):6.2f}")
result = evaluate(env, agent.greedy, n_episodes=100)
print(f"Greedy policy: mean return {result['mean_return']:.2f}, "
      f"success rate {result['success_rate']:.2f}")
