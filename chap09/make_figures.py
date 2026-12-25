"""
Draw the figures of Chapter 9 from results/mbrl_results.json, and the
diagram of the latent state.

Usage (from this folder):  python make_figures.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_table import methods_of

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE.parent / "latex" / "figures" / "chap09"
COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def moving_mean(x, w):
  c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
  return (c[w:] - c[:-w]) / w


def band(ax, x, curves, colour, label):
  """The mean over the seeds and the range from lowest to highest."""
  y = np.array(curves)
  ax.plot(x, y.mean(axis=0), c=colour, label=label)
  ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=colour, alpha=0.2,
                  lw=0)


def finish(ax, x, y, ncol):
  ax.set_xlabel(x)
  ax.set_ylabel(y)
  ax.grid(alpha=0.3)
  ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
            frameon=False, fontsize=9)


def tabular_figure(runs, experiment, window):
  fig, ax = plt.subplots(figsize=(6.5, 3.4))
  for colour, (method, rs) in zip(COLOURS, methods_of(runs, experiment)):
    curves = [moving_mean(r["train_returns"], window) for r in rs]
    band(ax, np.arange(window, window + len(curves[0])), curves, colour,
         method)
  finish(ax, "Training episode", f"Return (mean of {window} episodes)", 3)
  return fig


def learning_figure(runs, experiment, window):
  fig, ax = plt.subplots(figsize=(6.5, 3.8))
  shown = [(m, rs) for m, rs in methods_of(runs, experiment)
           if rs[0]["train_returns"]]
  for colour, (method, rs) in zip(COLOURS, shown):
    curves = [moving_mean(r["train_returns"], window) for r in rs]
    band(ax, np.array(rs[0]["end_steps"][window - 1:]) / 1000, curves,
         colour, method)
  text = ("Return of the episode" if window == 1
          else f"Return (mean of {window} episodes)")
  finish(ax, "Environment steps (thousands)", text, 3 if len(shown) == 3 else 2)
  return fig


def error_figure(runs):
  """Error of the angle against the number of predicted steps."""
  rs = dict(methods_of(runs, "pendulum")).get("Planning, five networks")
  fig, ax = plt.subplots(figsize=(6.5, 3.4))
  for colour, episodes in zip(COLOURS, rs[0]["model_errors"]):
    e = [r["model_errors"][episodes] for r in rs]
    x = np.arange(1, e[0]["horizon"] + 1)
    name = f"{episodes} episode" + "s" * (episodes != "1")
    band(ax, x, [v["free"] for v in e], colour, f"after {name}")
    ax.plot(x, np.mean([v["one_step"] for v in e], axis=0), c=colour, ls="--",
            label=f"after {name}, single steps")
  ax.set_yscale("log")
  finish(ax, "Predicted steps", "Mean error of the angle (degrees)", 2)
  return fig


def rssm_figure():
  """Two time steps of the recurrent state space model."""
  fig, ax = plt.subplots(figsize=(6.5, 3.0))
  ax.axis("off")
  ax.set_xlim(0, 13)
  ax.set_ylim(0, 6)

  def node(x, y, text, colour="white", square=False):
    ax.text(x, y, text, ha="center", va="center", fontsize=10, zorder=3,
            bbox=dict(boxstyle="square,pad=0.45" if square else
                      "circle,pad=0.35", fc=colour, ec="black", lw=0.8))

  def arrow(a, b, **kw):
    style = dict(arrowstyle="-|>", color="black", lw=0.9, shrinkA=15,
                 shrinkB=15)
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(style, **kw), zorder=1)
  blue, grey = "#cfe2f3", "#e6e6e6"
  for x, t in [(1.0, "t-1"), (5.0, "t")]:
    node(x, 4.8, f"$h_{{{t}}}$", blue, True)
    node(x, 2.6, f"$z_{{{t}}}$", blue)
    node(x, 0.6, f"$o_{{{t}}}$", grey)
    arrow((x, 0.6), (x, 2.6))
    arrow((x, 4.8), (x, 2.6))
  node(3.0, 5.5, "$a_{t-1}$", grey)
  arrow((1.0, 4.8), (5.0, 4.8))
  arrow((1.0, 2.6), (5.0, 4.8))
  arrow((3.0, 5.5), (5.0, 4.8), shrinkA=12)
  for x, t, last in [(9.0, "t+1", 5.0), (12.2, "t+2", 9.0)]:
    node(x, 4.8, f"$h_{{{t}}}$", blue, True)
    node(x, 2.6, f"$\\hat{{z}}_{{{t}}}$", "white")
    arrow((x, 4.8), (x, 2.6), ls="--")
    arrow((last, 4.8), (x, 4.8))
    arrow((last, 2.6), (x, 4.8))
  for x, t in [(7.0, "a_t"), (10.6, "a_{t+1}")]:
    node(x, 5.5, f"${t}$", "white")
  arrow((7.0, 5.5), (9.0, 4.8), shrinkA=12)
  arrow((10.6, 5.5), (12.2, 4.8), shrinkA=12)
  ax.axvline(6.6, 0, 0.75, c="grey", ls=":", lw=1)
  ax.text(3.0, 0.6, "real data", ha="center", fontsize=9)
  ax.text(10.0, 0.6, "imagination: no observations", ha="center", fontsize=9)
  return fig


if __name__ == "__main__":
  runs = json.loads((HERE / "results" / "mbrl_results.json").read_text())["runs"]
  have = {r["experiment"] for r in runs}
  figures = {"rssm.png": rssm_figure()}
  if "taxi" in have:
    figures["taxi_curves.png"] = tabular_figure(runs, "taxi", 20)
  if "frozenlake" in have:
    figures["frozenlake_curves.png"] = tabular_figure(runs, "frozenlake", 200)
  if "pendulum" in have:
    figures["pendulum_curves.png"] = learning_figure(runs, "pendulum", 1)
    figures["model_error.png"] = error_figure(runs)
  if "hidden" in have:
    figures["hidden_curves.png"] = learning_figure(runs, "hidden", 5)
  for name, fig in figures.items():
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    print("Wrote", FIGURES / name)
