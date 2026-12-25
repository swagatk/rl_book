from dynaq import DynaQAgent
from td_utils import make_env, run_episodes

env = make_env("taxi")
for n_planning in [0, 5, 50]:
  agent = DynaQAgent(env, n_planning, epsilon=0.1, eps_min=0.1,
                     seed=0)
  returns = agent.train(n_episodes=500)
  print(f"--- {n_planning} planning updates per step")
  for i in [0, 100, 400]:
    print(f"episodes {i:3d}-{i + 99:3d}: mean return "
          f"{sum(returns[i:i + 100]) / 100:7.1f}")
  result = run_episodes(env, agent.greedy, n_episodes=1000)
  print(f"greedy policy: success rate {result['success_rate']:.3f}")
