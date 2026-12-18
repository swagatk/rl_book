from qlearn import QLearningAgent
from sarsa import SarsaAgent
from td_utils import make_env, run_episodes

env = make_env("frozenlake")   # 4x4 map, not slippery
for Agent in [QLearningAgent, SarsaAgent]:
  agent = Agent(env, alpha=0.1, gamma=0.99, seed=0)
  returns = agent.train(n_episodes=1000)
  print(f"--- {Agent.__name__}")
  print(f"Mean return, last 100 training episodes: "
        f"{sum(returns[-100:]) / 100:.2f}")
  results = run_episodes(env, agent.greedy, n_episodes=1000, seed=0)
  print(f"Greedy policy: success rate {results['success_rate']:.3f}, "
        f"mean steps {results['mean_steps']:.1f}")
env.close()
