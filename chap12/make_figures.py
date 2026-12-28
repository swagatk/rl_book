"""
Draw the figures of Chapter 12 from results/rlhf_results.json, and the
diagram of the three stages.

Usage (from this folder):  python make_figures.py
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from balance import SPOT
from make_table import betas, gain, load, select

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE.parent / "latex" / "figures" / "chap12"


def box(ax, x, y, text, colour, w=2.0, h=0.62):
  ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=colour,
                             ec="black", lw=0.8))
  ax.text(x, y, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, start, end, text="", offset=(0, 0.12)):
  ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", lw=0.9,
                                               color="black"))
  ax.text((start[0] + end[0]) / 2 + offset[0],
          (start[1] + end[1]) / 2 + offset[1], text, ha="center",
          fontsize=7.5)


def pipeline_figure():
  blue, green, orange, grey = "#cfe2f3", "#d9ead3", "#fce5cd", "#eeeeee"
  fig, ax = plt.subplots(figsize=(7.4, 3.7))
  ax.set_xlim(-0.3, 11.1)
  ax.set_ylim(-0.75, 4.55)
  ax.axis("off")
  for y, text in [(4.0, "1. Clone"), (2.6, "2. Ask"), (0.9, "3. Improve")]:
    ax.text(-0.2, y, text, fontsize=10, weight="bold", va="center")
  box(ax, 3.0, 4.0, "demonstrations", grey)
  box(ax, 6.2, 4.0, "policy $\\pi_{\\rm ref}$", blue)
  arrow(ax, (4.0, 4.0), (5.2, 4.0), "cloning")
  box(ax, 3.0, 2.6, "pairs of episodes", grey, w=2.2)
  box(ax, 6.2, 2.6, "preferences $y_w\\succ y_l$", grey, w=2.3)
  box(ax, 9.6, 2.6, "reward model $r_\\psi$", green)
  arrow(ax, (4.1, 2.6), (5.05, 2.6), "human")
  arrow(ax, (7.35, 2.6), (8.6, 2.6), "fit")
  arrow(ax, (5.2, 3.85), (3.4, 2.95), "sample", (-0.45, 0.05))
  box(ax, 9.6, 0.9, "PPO with KL penalty", orange, w=2.7)
  box(ax, 6.2, 0.9, "DPO", orange, w=1.3)
  box(ax, 3.0, 0.1, "improved policy $\\pi_\\theta$", blue, w=2.5)
  arrow(ax, (9.6, 2.25), (9.6, 1.25))
  arrow(ax, (6.2, 2.25), (6.2, 1.25))
  arrow(ax, (5.55, 0.75), (4.3, 0.25))
  ax.plot([9.6, 9.6], [0.55, -0.05], c="black", lw=0.9)
  arrow(ax, (9.6, -0.05), (4.3, -0.05))
  return fig


def tradeoff_figure(runs):
  """Learned and true reward against the distance from the start."""
  fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
  start = np.mean([r["results"]["true"] for r in select(runs, "start")])
  for method, colour in [("PPO", "tab:red"), ("DPO", "tab:blue")]:
    points = []
    for b in betas(runs, method):
      rs = [r["results"] for r in select(runs, method, beta=b)]
      x = [max(r["kl"], 0.05) for r in rs]
      for ax, y in zip(axes, ([gain(r) for r in rs],
                              [r["true"] for r in rs])):
        ax.plot(x, y, ".", c=colour, ms=4, alpha=0.4)
      points.append((np.mean(x), np.mean([gain(r) for r in rs]),
                     np.mean([r["true"] for r in rs]), b))
    points = np.array(points)
    for ax, i in zip(axes, (1, 2)):
      ax.plot(points[:, 0], points[:, i], "o-", c=colour, ms=4.5,
              label=method)
  axes[0].set_ylabel("Learned reward, gain")
  axes[1].set_ylabel("True return")
  axes[1].axhline(start, c="black", ls=":", lw=1, label="start policy")
  best = select(runs, "true reward", 0, 0.0)
  axes[1].axhline(np.mean([r["results"]["true"] for r in best]),
                  c="tab:green", ls="--", lw=1, label="PPO, true reward")
  for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("KL divergence from the start policy")
    ax.grid(alpha=0.3)
  axes[0].legend(frameon=False, fontsize=8)
  axes[1].set_ylim(0.25, 1.15)
  axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
  fig.tight_layout()
  return fig


def history_figure(runs):
  """The two rewards during PPO without and with a KL penalty."""
  fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
  for b, colour in [(0.0, "tab:red"), (1.0, "tab:purple")]:
    h = np.array([r["history"] for r in select(runs, "PPO", beta=b)])
    for ax, i in zip(axes, (1, 0)):
      y = h[..., i] - (h[:, :1, i] if i == 1 else 0)
      x = np.arange(1, y.shape[1] + 1)
      ax.plot(x, y.mean(0), c=colour, label=f"$\\beta={b:g}$")
      ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.15,
                      lw=0)
  axes[0].set_ylabel("Learned reward, gain")
  axes[1].set_ylabel("True return")
  for ax in axes:
    ax.set_xlabel("Iteration of PPO")
    ax.grid(alpha=0.3)
  axes[0].legend(frameon=False, fontsize=8)
  fig.tight_layout()
  return fig


def reward_figure(runs):
  """What the reward model has learned about the place of the cart."""
  fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
  x = np.linspace(-2.4, 2.4, 49)
  ax, rs = axes[0], select(runs, "start")
  low, high = np.mean([r["compared"]["range98"] for r in rs], axis=0)
  ax.axvspan(low, high, color="0.88", lw=0, label="98% of the places")
  for r in rs:
    y = np.array(r["reward_at"])
    ax.plot(x, y - y[24], c="tab:red", lw=0.9, alpha=0.7,
            label="learned" if r is rs[0] else None)
  true = np.maximum(1 - np.abs(x - SPOT) / 2, 0)
  ax.plot(x, 0.1 * (true - true[24]), c="black", ls="--", label="true")
  ax.set_xlabel("Place of the cart")
  ax.set_ylabel("Reward, 0 in the middle")
  ax.legend(frameon=False, fontsize=8)
  ax = axes[1]
  for method, n, b, colour, name in [
      ("PPO", 500, 0.0, "tab:red", "PPO, $\\beta=0$"),
      ("DPO", 500, 0.1, "tab:blue", "DPO, $\\beta=0.1$"),
      ("true reward", 0, 0.0, "tab:green", "PPO, true reward"),
      ("start", 500, None, "0.5", "start policy")]:
    paths = [r["results"]["paths"] for r in select(runs, method, n, b)]
    for k, path in enumerate(np.array(paths)[:, :4].reshape(-1, 21)):
      ax.plot(np.arange(21) * 10, path, c=colour, lw=0.6, alpha=0.6,
              label=name if k == 0 else None)
  ax.axhline(SPOT, c="black", ls="--", lw=0.8)
  ax.axhline(2.4, c="black", lw=0.8)
  ax.set_ylim(-1.6, 2.65)
  ax.set_xlabel("Step")
  ax.set_ylabel("Place of the cart")
  ax.legend(frameon=False, fontsize=7, loc="lower left", ncol=2)
  fig.tight_layout()
  return fig


def main():
  runs = load()
  FIGURES.mkdir(parents=True, exist_ok=True)
  start = [("start", 500, None), ("PPO", 500, 0.0), ("DPO", 500, 0.1),
           ("true reward", 0, 0.0)]
  jobs = {"pipeline.png": (pipeline_figure, None),
          "tradeoff.png": (tradeoff_figure, start),
          "history.png": (history_figure, [("PPO", 500, 0.0),
                                           ("PPO", 500, 1.0)]),
          "reward.png": (reward_figure, start)}
  for name, (draw, needed) in jobs.items():
    if needed and not all(select(runs, *x) for x in needed):
      print("Skipped", name, "because some of its runs are missing")
      continue
    fig = draw(runs) if needed else draw()
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", FIGURES / name)


if __name__ == "__main__":
  main()
