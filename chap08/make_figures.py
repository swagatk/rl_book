"""
Draw the training curves of Chapter 8 from results/sac_results.json, and
the diagram of the squashed Gaussian policy.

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

FIGURES = HERE.parent / "latex" / "figures" / "chap08"
WINDOW = {"pendulum": 10, "lunarlander": 20, "fetch": 20}


def groups_of(runs, experiment):
  runs = sorted((r for r in runs if r["experiment"] == experiment),
                key=lambda r: r["order"])
  return [(m, [r for r in runs if r["method"] == m])
          for m in dict.fromkeys(r["method"] for r in runs)]


def training_figure(runs, experiment):
  groups = groups_of(runs, experiment)
  fig, ax = plt.subplots(figsize=(6.5, 3.8))
  plot_curves(ax, groups, WINDOW[experiment])
  if len(groups) > 2:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False)
  return fig


def temperature_figure(runs):
  """The temperature of plain SAC in every run, on a log scale."""
  names = {"pendulum": "Pendulum", "lunarlander": "Lunar Lander",
           "fetch": "FetchReachDense"}
  here = [e for e in names if any(r["experiment"] == e for r in runs)]
  fig, axes = plt.subplots(1, len(here), figsize=(6.5, 2.5), sharey=True,
                           squeeze=False)
  for ax, experiment in zip(axes[0], here):
    for r in dict(groups_of(runs, experiment)).get("SAC", []):
      ax.semilogy(np.array(r["end_steps"]) / 1000, r["alphas"],
                  c="tab:blue", lw=0.8, alpha=0.7)
    ax.set_title(names[experiment], fontsize=9)
    ax.set_xlabel("Steps (thousands)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
  axes[0][0].set_ylabel("Temperature $\\alpha$", fontsize=8)
  fig.tight_layout()
  return fig


def squash_figure():
  """Density of a = tanh(u) for three Gaussians."""
  fig, ax = plt.subplots(figsize=(6.5, 2.6))
  a = np.linspace(-0.9999, 0.9999, 4001)
  u = np.arctanh(a)
  for (mu, sigma), c in zip([(0.0, 0.3), (1.0, 0.5), (0.0, 1.5)],
                            ["tab:blue", "tab:orange", "tab:green"]):
    p = (np.exp(-0.5 * ((u - mu) / sigma)**2)
         / (sigma * np.sqrt(2 * np.pi)) / (1 - a**2))
    ax.plot(a, p, c=c, label=f"$\\mu={mu:g}$, $\\sigma={sigma:g}$")
  ax.set_xlabel("action $a = \\tanh(u)$")
  ax.set_ylabel("density $\\pi(a|s)$")
  ax.set_xlim(-1, 1)
  ax.set_ylim(0)
  ax.legend(frameon=False)
  ax.grid(alpha=0.3)
  return fig


if __name__ == "__main__":
  runs = json.loads((HERE / "results" / "sac_results.json").read_text())["runs"]
  figures = {"squashed_gaussian.png": squash_figure(),
             "temperature.png": temperature_figure(runs)}
  for experiment in WINDOW:
    if any(r["experiment"] == experiment for r in runs):
      figures[f"{experiment}_curves.png"] = training_figure(runs, experiment)
  for name, fig in figures.items():
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    print("Wrote", FIGURES / name)
