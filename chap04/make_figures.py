"""
Plot the training curves of Q-learning and SARSA on Taxi from
results/td_results.json: the return of each training episode, averaged
over the last 100 episodes, then over the training seeds (line: mean,
band: lowest to highest seed).

Usage (from this folder):  python make_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WINDOW = 100


def moving_average(x, w=WINDOW):
  c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
  return (c[w:] - c[:-w]) / w


if __name__ == "__main__":
  with open("results/td_results.json") as f:
    runs = json.load(f)["runs"]
  fig, ax = plt.subplots(figsize=(6.5, 4))
  for method, colour in [("Q-learning", "tab:blue"), ("SARSA", "tab:orange")]:
    curves = np.array([moving_average(r["train_returns"]) for r in runs
                       if r["env"] == "taxi" and r["method"] == method])
    x = np.arange(WINDOW, WINDOW + curves.shape[1])
    ax.plot(x, curves.mean(axis=0), c=colour, label=f"{method} (mean)")
    ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=colour,
                    alpha=0.2, label=f"{method} (range over {len(curves)} seeds)")
  ax.set_xlabel("Training episode")
  ax.set_ylabel(f"Return (mean of last {WINDOW} episodes)")
  ax.set_ylim(-250, 15)
  ax.grid(alpha=0.3)
  ax.legend(loc="lower right")
  out = "../latex/figures/chap04/qlearn_sarsa_taxi.png"
  fig.savefig(out, dpi=150, bbox_inches="tight")
  print("Wrote", out)
