"""
Draw the Chapter 3 Blackjack figures from results/mc_results.json,
and the two example deals of Figure 3.2 (draw_states.py).
Usage (from this folder):  python make_figures.py
"""
import json

import draw_states
from plot_blackjack import plot_blackjack_policy, plot_blackjack_values

FIG = "../latex/figures/chap03/"


def unkey(d):
  return {tuple(int(x) for x in k.split(",")): v for k, v in d.items()}


if __name__ == "__main__":
  with open("results/mc_results.json") as f:
    data = json.load(f)
  pred = data["prediction"]
  plot_blackjack_values(unkey(pred["first_visit"]["V"]), FIG + "bj_v_surf.png")
  run = data["control"]["runs"][0]
  plot_blackjack_values(unkey(run["V"]), FIG + "bj_mcc_v.png")
  plot_blackjack_policy([unkey(run["policy"]),
                         unkey(data["baselines"]["optimal_policy"])],
                        [f"Monte Carlo control (seed {run['seed']})",
                         "Optimal (dynamic programming)"],
                        FIG + "bj_mcc_policy.png")
  print("Wrote", FIG + "bj_v_surf.png, bj_mcc_v.png, bj_mcc_policy.png")
  draw_states.main()                 # Figure 3.2, from the environment
