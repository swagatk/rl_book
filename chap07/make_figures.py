"""
Draw the training curves of Chapter 7 from results/ac_results.json, and
the diagram of A2C and A3C.

Usage (from this folder):  python make_figures.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "chap05"))
from curves import plot_curves

FIGURES = HERE.parent / "latex" / "figures" / "chap07"
WINDOW = {"cartpole": 20, "lunarlander": 50}


def training_figure(runs, experiment):
  runs = sorted((r for r in runs if r["experiment"] == experiment),
                key=lambda r: r["order"])
  groups = [(m, [r for r in runs if r["method"] == m])
            for m in dict.fromkeys(r["method"] for r in runs)]
  fig, ax = plt.subplots(figsize=(6.5, 3.8))
  plot_curves(ax, groups, WINDOW[experiment])
  if len(groups) > 2:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False)
  return fig


def box(ax, x, y, w, h, text, colour="0.93"):
  ax.add_patch(plt.Rectangle((x, y), w, h, fc=colour, ec="0.3"))
  ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)


def arrow(ax, start, end, **kw):
  ax.annotate("", xy=end, xytext=start,
              arrowprops=dict(arrowstyle="->", color="0.3", **kw))


def architecture_figure():
  fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.9))
  columns = [0.0, 1.1, 2.6]
  for ax in (left, right):
    ax.set_xlim(-0.05, 3.55)
    ax.set_ylim(-0.05, 3.0)
    ax.axis("off")
    ax.text(2.3, 0.3 if ax is left else 0.65, "...", ha="center")
  left.set_title("(a) A2C: one process", fontsize=9)
  box(left, 0, 2.2, 3.5, 0.7, "actor and critic\n(one update per batch)")
  box(left, 0, 1.15, 3.5, 0.45, "one batch from all environments")
  arrow(left, (2.9, 1.6), (2.9, 2.2))
  left.text(2.82, 1.9, "gradient", ha="right", va="center", fontsize=8)
  arrow(left, (0.5, 2.2), (0.5, 1.6))
  left.text(0.58, 1.9, "actions", va="center", fontsize=8)
  for x, name in zip(columns, ["1", "2", "$N$"]):
    box(left, x, 0, 0.9, 0.7, f"environ-\nment {name}")
    arrow(left, (x + 0.45, 1.15), (x + 0.45, 0.7))
    arrow(left, (x + 0.45, 0.7), (x + 0.45, 1.15))
  right.set_title("(b) A3C: one process for each worker", fontsize=9)
  box(right, 0, 2.2, 3.5, 0.7, "shared actor and critic\n(global weights)")
  for x, name in zip(columns, ["1", "2", "$N$"]):
    box(right, x, 0, 0.9, 1.45,
        f"worker {name}\n\nown copy of\nthe networks\n\nown envi-\nronment")
    arrow(right, (x + 0.25, 2.2), (x + 0.25, 1.45))
    arrow(right, (x + 0.65, 1.45), (x + 0.65, 2.2))
  right.text(0.2, 1.83, "weights", ha="right", va="center", fontsize=7,
             rotation=90)
  right.text(0.72, 1.83, "gradient", ha="left", va="center", fontsize=7,
             rotation=90)
  fig.tight_layout()
  return fig


if __name__ == "__main__":
  runs = json.loads((HERE / "results" / "ac_results.json").read_text())["runs"]
  figures = {"a2c_a3c.png": architecture_figure()}
  for experiment in WINDOW:
    if any(r["experiment"] == experiment for r in runs):
      figures[f"{experiment}_curves.png"] = training_figure(runs, experiment)
  for name, fig in figures.items():
    fig.savefig(FIGURES / name, dpi=150 if "curves" in name else 200,
                bbox_inches="tight")
    print("Wrote", FIGURES / name)
