"""
Draw the training curves of Chapter 5 from results/dqn_results.json.

Usage (from this folder):  python make_figures.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from curves import plot_curves
from make_table import ROWS

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE.parent / "latex" / "figures" / "chap05"
WINDOW = {"cartpole": 20, "mountaincar": 20, "atari": 20}


def make_figure(runs, experiment):
  runs = [r for r in runs if r["experiment"] == experiment]
  groups = [(name, [r for r in runs if r["method"] == method])
            for method, name in ROWS[experiment] if method != "random"]
  fig, ax = plt.subplots(figsize=(6.5, 3.8))
  plot_curves(ax, groups, runs[0]["steps"], WINDOW[experiment])
  if experiment == "atari":
    scores = [r["mean_return"] for r in runs if r["method"] == "random"]
    ax.axhline(np.mean(scores), c="0.4", ls="--", label="Random policy")
    ax.legend()
  return fig


if __name__ == "__main__":
  runs = json.loads((HERE / "results" / "dqn_results.json").read_text())["runs"]
  for experiment in ROWS:
    if any(r["experiment"] == experiment for r in runs):
      out = FIGURES / f"{experiment}_curves.png"
      fig = make_figure(runs, experiment)
      fig.savefig(out, dpi=150, bbox_inches="tight")
      plt.close(fig)
      print("Wrote", out)
