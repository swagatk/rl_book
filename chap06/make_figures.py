"""
Draw the training curves of Chapter 6 from results/pg_results.json, and
the diagram of the clipped objective.

Usage (from this folder):  python make_figures.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "chap05"))
from curves import plot_curves

FIGURES = HERE.parent / "latex" / "figures" / "chap06"
WINDOW = {"cartpole": 20, "lunarlander": 50, "pendulum": 20,
          "lunarlander_cont": 50}


def training_figure(runs, experiment):
  runs = sorted((r for r in runs if r["experiment"] == experiment),
                key=lambda r: r["order"])
  groups = [(m, [r for r in runs if r["method"] == m])
            for m in dict.fromkeys(r["method"] for r in runs)]
  fig, ax = plt.subplots(figsize=(6.5, 3.8))
  plot_curves(ax, groups, runs[0]["steps"], WINDOW[experiment])
  return fig


def clip_figure(epsilon=0.2):
  """The clipped objective for one sample, as a function of the ratio."""
  fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
  r = np.linspace(0, 2, 401)
  for ax, adv in zip(axes, [1.0, -1.0]):
    clipped = np.clip(r, 1 - epsilon, 1 + epsilon)
    ax.plot(r, r * adv, c="0.6", ls="--", label="$r A$")
    ax.plot(r, np.minimum(r * adv, clipped * adv), c="tab:blue",
            label="$J^{CLIP}$")
    ax.plot(1, adv, "o", c="tab:red")
    edge = 1 + epsilon * np.sign(adv)
    ax.axvline(edge, c="0.6", lw=0.8, ls=":")
    ax.set_xticks([0, 1, edge], ["0", "1", "$1+\\epsilon$" if adv > 0
                                 else "$1-\\epsilon$"])
    ax.set_yticks([0])
    ax.set_xlabel("probability ratio $r$")
    ax.set_title("$A > 0$" if adv > 0 else "$A < 0$")
    ax.legend()
  fig.tight_layout()
  return fig


if __name__ == "__main__":
  runs = json.loads((HERE / "results" / "pg_results.json").read_text())["runs"]
  figures = {"ppo_clip.png": clip_figure()}
  for experiment in WINDOW:
    if any(r["experiment"] == experiment for r in runs):
      figures[f"{experiment}_curves.png"] = training_figure(runs, experiment)
  for name, fig in figures.items():
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    print("Wrote", FIGURES / name)
