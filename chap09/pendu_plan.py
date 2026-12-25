import numpy as np
from mb_utils import make_env, seed_everything
from planner import PlanningAgent, train_planner

seed_everything(0)
env = make_env("Pendulum-v1")
agent = PlanningAgent(n_states=3, n_actions=1)
end_steps, scores = train_planner(env, agent, n_episodes=10)
for i, score in enumerate(scores):
  print(f"episode {i}: return {score:7.1f}"
        + (" (random actions)" if i == 0 else ""))
print(f"Mean of the last 5 episodes: {np.mean(scores[-5:]):.1f}")
