import numpy as np
from sac import SACAgent, train_sac
from sac_utils import evaluate, make_env, seed_everything

seed_everything(0)
env = make_env("Pendulum-v1")
agent = SACAgent(n_states=3, n_actions=1)
end_steps, scores, alphas = train_sac(env, agent, n_steps=20_000)
for i in range(0, 100, 20):
  print(f"episodes {i:2d}-{i + 19:2d}: "
        f"mean return {np.mean(scores[i:i + 20]):8.1f}, "
        f"temperature {alphas[i + 19]:.3f}")
result = evaluate(env, agent.greedy, n_episodes=100)
print(f"Greedy policy: mean return {result['mean_return']:.1f}")
