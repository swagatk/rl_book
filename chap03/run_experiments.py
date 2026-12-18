"""
Run the Chapter 3 experiments on Blackjack and save the results, with
provenance, to results/mc_results.json:
- Monte Carlo prediction of the sample policy (first-visit and
  every-visit), compared with its exact values;
- Monte Carlo control with five seeds, each learned policy evaluated
  exactly with blackjack_exact.py;
- exact baselines: optimal, sample, random and always-stick policies.
make_table.py and make_figures.py turn the file into the table and
figures in the chapter.

Usage (from this folder):  python run_experiments.py   (about 8 minutes)
"""
import json
import os
import time

import numpy as np

import blackjack_exact as bj
from mc_control import MCControlAgent
from mc_prediction import mc_predict, q_to_v, sample_policy, sample_policy_probs
from mc_utils import make_env, provenance

PRED_EPISODES = 500_000
CONTROL_EPISODES = 500_000
CONTROL_SEEDS = [0, 1, 2, 3, 4]
CONTROL = dict(alpha=0.01, gamma=1.0, epsilon=1.0, eps_min=0.01, decay=0.9999)


def key(s):
  return ",".join(map(str, s))


def as_probs(policy):
  """Deterministic policy dict -> probs function (unvisited: stick)."""
  return lambda s: (0.0, 1.0) if policy.get(s, 0) else (1.0, 0.0)


def errors(V, V_exact):
  """Errors over the states plotted in the chapter (sums 12 to 21)."""
  e = np.array([V[s] - V_exact[s] for s in V if s[0] >= 12])
  return {"states": int(e.size), "rmse": float(np.sqrt(np.mean(e**2))),
          "max_abs": float(np.max(np.abs(e)))}


def prediction():
  _, V_exact, _ = bj.evaluate(sample_policy_probs)
  out = {"episodes": PRED_EPISODES, "seed": 0, "gamma": 1.0}
  for name, first in [("first_visit", True), ("every_visit", False)]:
    start = time.perf_counter()
    Q, _ = mc_predict(make_env(), sample_policy, PRED_EPISODES,
                      first_visit=first, seed=0)
    V = q_to_v(Q, sample_policy_probs)
    out[name] = {"V": {key(s): v for s, v in V.items()},
                 "error": errors(V, V_exact),
                 "seconds": round(time.perf_counter() - start, 1)}
    print(name, out[name]["error"])
  out["V_exact"] = {key(s): v for s, v in V_exact.items()}
  return out


def control():
  best = bj.optimal_policy()
  runs = []
  for seed in CONTROL_SEEDS:
    start = time.perf_counter()
    agent = MCControlAgent(make_env(), seed=seed, **CONTROL)
    agent.train(CONTROL_EPISODES)
    policy = agent.greedy_policy()
    runs.append({
        "seed": seed,
        "expected_return": bj.evaluate(as_probs(policy))[2],
        "states_differing": sum(policy.get(s, 0) != a for s, a in best.items()),
        "states_unvisited": sum(s not in policy for s in best),
        "final_epsilon": agent.epsilon,
        "policy": {key(s): a for s, a in policy.items()},
        "V": {key(s): float(np.max(q)) for s, q in agent.Q.items()},
        "seconds": round(time.perf_counter() - start, 1)})
    print("seed", seed, runs[-1]["expected_return"], runs[-1]["states_differing"])
  return {"episodes": CONTROL_EPISODES, "hyperparameters": CONTROL, "runs": runs}


def baselines():
  best = bj.optimal_policy()
  return {"Optimal policy (dynamic programming)": bj.evaluate(None)[2],
          "Sample policy (Section MC prediction)": bj.evaluate(sample_policy_probs)[2],
          "Random policy": bj.evaluate(lambda s: (0.5, 0.5))[2],
          "Always stick": bj.evaluate(lambda s: (1.0, 0.0))[2],
          "optimal_policy": {key(s): a for s, a in best.items()},
          "states": len(best)}


def main(out="results/mc_results.json"):
  record = provenance()
  data = {"prediction": prediction(), "control": control(),
          "baselines": baselines(), "provenance": record}
  os.makedirs(os.path.dirname(out), exist_ok=True)
  with open(out, "w") as f:
    json.dump(data, f, indent=1)
  print("Saved", out)


if __name__ == "__main__":
  main()
