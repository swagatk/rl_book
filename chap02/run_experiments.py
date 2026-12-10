"""
Evaluate every Chapter 2 method on Frozen Lake and Taxi and save the
results, with provenance, to results/dp_results.json.
make_table.py turns that file into the table in the chapter.

Usage (from this folder):  python run_experiments.py
"""
import json
import os
import time

from dp_utils import make_env, provenance, run_episodes
from policy_iteration_1 import PolicyIterationAgent
from policy_iteration_2 import PolicyIterationAgent2
from policy_iteration_3 import PolicyIterationAgent3
from value_iteration import ValueIterationAgent

EPISODES, SEED, GAMMA = 1000, 0, 0.99
METHODS = {
    "Random policy": None,
    "Value iteration": ValueIterationAgent,
    "Policy iteration (deterministic)": PolicyIterationAgent,
    "Policy iteration (stochastic)": PolicyIterationAgent2,
    "Policy iteration (vectorised)": PolicyIterationAgent3,
}


def main(out="results/dp_results.json"):
  record = provenance(episodes=EPISODES, seed=SEED, gamma=GAMMA)
  rows = []
  for env_name in ["frozenlake", "taxi"]:
    for method, Agent in METHODS.items():
      env = make_env(env_name)
      start = time.perf_counter()
      if Agent is None:
        env.action_space.seed(SEED)
        res = run_episodes(env, lambda s: env.action_space.sample(), EPISODES, SEED)
      else:
        res = Agent(env, gamma=GAMMA).train_and_validate(EPISODES, SEED)
      res.update(env=env_name, method=method,
                 seconds=round(time.perf_counter() - start, 2))
      print(res)
      rows.append(res)
      env.close()
  os.makedirs(os.path.dirname(out), exist_ok=True)
  with open(out, "w") as f:
    json.dump({"results": rows, "provenance": record}, f, indent=2)
  print("Saved", out)


if __name__ == "__main__":
  main()
