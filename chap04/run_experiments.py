"""
Train Q-learning and SARSA on Frozen Lake (not slippery) and Taxi with
ten seeds each, evaluate every greedy policy on 1000 seeded episodes
(seeds 0 to 999, the same episodes as in Chapter 2), and save the
results, with provenance, to results/td_results.json.
make_table.py and make_figures.py turn it into the table and figure.

Usage (from this folder):  python run_experiments.py   (about 5 minutes)
"""
import json
import os
import time

from qlearn import QLearningAgent
from sarsa import SarsaAgent
from td_utils import make_env, provenance, run_episodes

SEEDS = list(range(10))
EPISODES = {"frozenlake": 1000, "taxi": 20_000}
HYPER = dict(alpha=0.1, gamma=0.99, epsilon=1.0, eps_min=0.01, decay=0.999)
AGENTS = {"Q-learning": QLearningAgent, "SARSA": SarsaAgent}
EVAL_EPISODES, EVAL_SEED = 1000, 0


def main(out="results/td_results.json"):
  record = provenance(hyperparameters=HYPER, episodes=EPISODES, seeds=SEEDS,
                      eval_episodes=EVAL_EPISODES, eval_seed=EVAL_SEED)
  runs = []
  for env_name, n_episodes in EPISODES.items():
    for method, Agent in AGENTS.items():
      for seed in SEEDS:
        env = make_env(env_name)
        start = time.perf_counter()
        agent = Agent(env, seed=seed, **HYPER)
        train_returns = agent.train(n_episodes)
        res = run_episodes(env, agent.greedy, EVAL_EPISODES, EVAL_SEED)
        res.update(env=env_name, method=method, seed=seed,
                   train_returns=[int(r) for r in train_returns],
                   q_start_frozenlake=(agent.Q[0].tolist()
                                       if env_name == "frozenlake" else None),
                   seconds=round(time.perf_counter() - start, 2))
        print(env_name, method, seed, res["mean_return"], res["success_rate"])
        runs.append(res)
        env.close()
  os.makedirs(os.path.dirname(out), exist_ok=True)
  with open(out, "w") as f:
    json.dump({"runs": runs, "provenance": record}, f)
  print("Saved", out)


if __name__ == "__main__":
  main()
