"""
Draw the figures of Chapter 11 from results/diffusion_results.json.

Usage (from this folder):  python make_figures.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_table import load, select
from obstacle import RADIUS, STEP

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE.parent / "latex" / "figures" / "chap11"


def paths(chunks, start):
  """The positions that follow from chunks of movements."""
  steps = STEP * np.asarray(chunks)
  first = np.tile(start, (len(steps), 1, 1))
  return np.concatenate([first, start + np.cumsum(steps, axis=1)], axis=1)


def obstacle_axes(ax, title):
  ax.add_patch(plt.Circle((0, 0), RADIUS, fc="0.75", ec="0.4"))
  ax.plot([0], [1], "*", c="tab:green", ms=10)
  ax.set_xlim(-1.1, 1.1)
  ax.set_ylim(-1.25, 1.25)
  ax.set_aspect("equal")
  ax.set_xticks([])
  ax.set_yticks([])
  ax.set_title(title, fontsize=9)


def denoising_figure(runs):
  """100 chunks for one state, at four steps of the denoising process."""
  p = select(runs, "obstacle", "Diffusion")[0]["probe"]
  start = np.array(p["state"][:2])
  fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
  for ax, k in zip(axes, ["50", "30", "15", "0"]):
    obstacle_axes(ax, f"$k={k}$")
    for path in paths(p["denoising"][k], start):
      ax.plot(*path.T, c="tab:blue", alpha=0.25, lw=0.7)
  return fig


def plans_figure(runs):
  """What four policies plan for the same state."""
  fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
  for ax, (policy, title) in zip(axes, [
      ("squared error", "Squared error"), ("absolute error", "Absolute error"),
      ("ACT", "ACT"), ("Diffusion", "Diffusion Policy")]):
    obstacle_axes(ax, title)
    p = select(runs, "obstacle", policy)[0]["probe"]
    plans = paths(p["plans"], np.array(p["state"][:2]))
    fixed = len(plans) if policy == "Diffusion" else 1
    for path in plans if policy == "Diffusion" else plans[1:]:
      ax.plot(*path.T, c="tab:blue", alpha=0.5, lw=0.8)
    if fixed == 1:              # a plan without randomness; ACT: z = 0
      ax.plot(*plans[0].T, c="black", lw=1.8)
  return fig


def waiting_figure(runs):
  """The planned vertical action when the gripper is above the cube."""
  fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
  for ax, (policy, title) in zip(axes, [("ACT", "ACT"),
                                        ("Diffusion", "Diffusion Policy")]):
    plans = np.array(select(runs, "hesitant", policy)[0]["probe"]["plans"])
    steps = np.arange(1, plans.shape[1] + 1)
    sampled = plans[1:] if policy == "ACT" else plans
    for i, y in enumerate(sampled[:, :, 2]):
      ax.plot(steps, y, c="tab:blue", alpha=0.35, lw=0.8, label=None if i
              else "$z$ at random" if policy == "ACT" else "samples")
    if policy == "ACT":
      ax.plot(steps, plans[0, :, 2], c="black", lw=2, label="$z=0$")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Planned step")
    ax.set_ylim(-1.35, 0.25)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
  axes[0].set_ylabel("Vertical action")
  return fig


def sides_figure(runs):
  """Where the plans pass the obstacle, for all start positions."""
  data = json.loads((HERE / "results" / "sides.json").read_text())
  fig, axes = plt.subplots(1, 4, figsize=(8, 2.5), sharey=True)
  for ax, (policy, title) in zip(axes, [
      ("squared error", "Squared error"), ("absolute error", "Absolute error"),
      ("ACT", "ACT, $z=0$"), ("Diffusion", "Diffusion Policy")]):
    run = [r for r in data["runs"]
           if (r["policy"], r["seed"]) == (policy, 0)][0]
    ax.axhspan(-RADIUS, RADIUS, color="0.85", lw=0)
    ax.plot(*np.array(run["demos"], float).T, "x", c="tab:orange", ms=4,
            label="demonstrations")
    points = [(s, x) for s, xs in zip(data["starts"], run["crossing"])
              for x in xs if x is not None]
    ax.plot(*np.array(points).T, ".", c="tab:blue", ms=3, label="plans")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Start position", fontsize=9)
    ax.tick_params(labelsize=8)
  axes[0].set_ylabel("Passes at", fontsize=9)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(handles, labels, ncol=2, frameon=False, fontsize=8,
             loc="upper center", bbox_to_anchor=(0.5, 1.07))
  return fig


def horizon_figure():
  """Observation, prediction and execution horizon on a time line."""
  fig, ax = plt.subplots(figsize=(7, 1.9))
  ax.set_xlim(-2.6, 15)
  ax.set_ylim(-1.1, 3.0)
  ax.axis("off")
  for row, start in [(1.5, 0), (0, 4)]:
    for i in range(-1, 1):
      ax.add_patch(plt.Rectangle((start + i, row), 0.9, 0.8, fc="#fce5cd",
                                 ec="black", lw=0.7))
    for i in range(8):
      ax.add_patch(plt.Rectangle(
          (start + i + 1, row), 0.9, 0.8, ec="black", lw=0.7,
          fc="#6fa8dc" if i < 4 else "#e3eef9"))
  text = dict(ha="center", fontsize=9)
  ax.text(-0.25, 2.45, "$T_o$ states", **text)
  ax.text(3.0, 2.45, "$T_a$ actions executed", **text)
  ax.text(6.95, 2.45, "not executed", **text)
  ax.text(8.95, -0.65, "the next chunk, $T_p$ actions, from new states",
          **text)
  ax.annotate("", (14.8, -0.9), (-1, -0.9),
              arrowprops=dict(arrowstyle="-|>", lw=0.8))
  ax.text(14.9, -0.98, "time", fontsize=9, ha="left")
  return fig


def main():
  runs, _ = load()
  FIGURES.mkdir(parents=True, exist_ok=True)
  jobs = {"horizons.png": (horizon_figure, []),
          "denoising.png": (denoising_figure, [("obstacle", "Diffusion")]),
          "plans.png": (plans_figure, [("obstacle", p) for p in (
              "squared error", "absolute error", "ACT", "Diffusion")]),
          "sides.png": (sides_figure, []),
          "waiting.png": (waiting_figure, [("hesitant", "ACT"),
                                           ("hesitant", "Diffusion")])}
  for name, (draw, needed) in jobs.items():
    if not all(select(runs, *x) for x in needed):
      print("Skipped", name, "because some of its runs are missing")
      continue
    if draw is sides_figure and not (HERE / "results"
                                     / "sides.json").exists():
      print("Skipped", name, "because sides.py has not been run")
      continue
    fig = draw() if draw is horizon_figure else draw(runs)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", FIGURES / name)


if __name__ == "__main__":
  main()
